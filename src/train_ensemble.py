"""Five fixed-epoch seed trials; final refits require a frozen validation gate.

Validation stage opens train_split and raw-validation CSV only, never held-out
test or submission inputs. 'Clear improvement' is predeclared as >=1% relative
RMSLE improvement over the best of seeds 1..5, not over their average score.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from src.ensemble import forecast_raw_logs, make_forecast_dataset, mean_log_forecasts, sales_from_logs
from src.metrics import rmsle
from src.train import save_json
from src.train_final import train_final


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
SEEDS = (1, 2, 3, 4, 5)
MIN_RELATIVE_IMPROVEMENT = .01


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_seed(seed, folder):
    train = pd.read_csv(DATA/"train_split.csv", parse_dates=["date"])
    validation = pd.read_csv(DATA/"validate_split_with_zeros.csv", parse_dates=["date"])
    checkpoint = torch.load(folder/"gru_final.pt", map_location="cpu", weights_only=False)
    if checkpoint["epoch"] != 3 or checkpoint["config"]["seed"] != seed:
        raise ValueError("Sai epoch hoặc seed checkpoint")
    cutoff = pd.Timestamp("2017-07-14")
    if checkpoint["training_cutoff"] != str(cutoff.date()):
        raise ValueError("Checkpoint đã thấy dữ liệu sau train_split")
    zero_keys = set(zip(validation.store_nbr, validation.family))-set(zip(train.store_nbr, train.family))
    if len(zero_keys) != 57:
        raise ValueError("Cần đúng 57 chuỗi zero ngoài train")
    dataset = make_forecast_dataset(train, validation, checkpoint, cutoff, zero_keys, DATA)
    predictions = forecast_raw_logs(checkpoint, dataset, validation, zero_keys)
    predictions["sales"] = validation.sales.to_numpy()
    predictions["prediction"] = sales_from_logs(predictions.raw_log_prediction)
    predictions["zero_rule"] = [key in zero_keys for key in zip(predictions.store_nbr, predictions.family)]
    if len(predictions) != 28512 or int(predictions.zero_rule.sum()) != 912:
        raise ValueError("Không đủ các dòng validation/zero")
    score = rmsle(predictions.sales, predictions.prediction)
    predictions.to_csv(folder/"validation_predictions.csv", index=False)
    report = {"seed": seed, "epoch": 3, "validation_rmsle": score,
              "rows": 28512, "model_series": 1725, "zero_series": 57,
              "checkpoint_sha256": digest(folder/"gru_final.pt"),
              "raw_log_predictions_saved": True,
              "zero_rule": "57 series are never passed through the model"}
    save_json(folder/"validation_metrics.json", report)
    print(f"[seed {seed}] validation RMSLE={score:.8f}", flush=True)
    return report


def train_seed(seed, stage):
    folder = ROOT/f"models/ensemble_{stage}"/f"seed_{seed}"
    filename, rows, end = (("train_split.csv", 1265907, "2017-07-14") if stage == "val"
                            else ("train_filtered.csv", 1321107, "2017-08-15"))
    report = train_final(DATA/filename, rows, folder, seed=seed, training_end=end, threads=2)
    if stage == "val":
        return evaluate_seed(seed, folder)
    return {"seed": seed, "checkpoint": str(folder/"gru_final.pt"),
            "checkpoint_sha256": report["checkpoint_sha256"], "epochs": 3}


def summarize_validation(folder, manifest, elapsed):
    individual, logs, canonical = [], [], None
    for seed in SEEDS:
        individual.append(json.loads((folder/f"seed_{seed}/validation_metrics.json").read_text()))
        frame = pd.read_csv(folder/f"seed_{seed}/validation_predictions.csv")
        if canonical is None:
            canonical = frame
        else:
            np.testing.assert_array_equal(canonical.id, frame.id)
            np.testing.assert_array_equal(canonical.sales, frame.sales)
            np.testing.assert_array_equal(canonical.zero_rule, frame.zero_rule)
        logs.append(frame.raw_log_prediction.to_numpy())
    combined = mean_log_forecasts(logs)
    result = canonical[["id", "date", "store_nbr", "family", "sales", "zero_rule"]].copy()
    result["ensemble_raw_log_prediction"] = combined
    result["ensemble_prediction"] = sales_from_logs(combined)
    if not result.loc[result.zero_rule, "ensemble_prediction"].eq(0).all():
        raise ValueError("Luật zero bị thay đổi khi ensemble")
    score = rmsle(result.sales, result.ensemble_prediction)
    best = min(individual, key=lambda x: x["validation_rmsle"])
    improvement = (best["validation_rmsle"]-score)/best["validation_rmsle"]
    eligible = bool(improvement >= manifest["minimum_relative_improvement"])
    result.to_csv(folder/"ensemble_validation_predictions.csv", index=False)
    report = {"status": "completed", "manifest": manifest,
              "individual": individual, "best_seed": best["seed"],
              "best_seed_rmsle": best["validation_rmsle"], "ensemble_rmsle": score,
              "relative_improvement_over_best_seed": improvement,
              "minimum_relative_improvement": manifest["minimum_relative_improvement"],
              "eligible_for_final": eligible, "elapsed_seconds": elapsed,
              "aggregation": "mean of unnormalized raw model log-sales; expm1 and clip only after averaging",
              "held_out_test_opened": False, "submission_changed": False}
    if digest(ROOT/"src/predict.py") != manifest["predict_source_sha256"]:
        raise ValueError("predict.py bị thay đổi trước quyết định validation")
    if digest(ROOT/"submission.csv") != manifest["existing_submission_sha256"]:
        raise ValueError("submission hiện tại bị thay đổi trong giai đoạn validation")
    save_json(folder/"metrics.json", report)
    print("| Model | Epoch | Validation RMSLE |", flush=True)
    print("|---|---:|---:|", flush=True)
    for row in individual:
        print(f"| seed {row['seed']} | 3 | {row['validation_rmsle']:.8f} |", flush=True)
    print(f"| ensemble log mean | 3 each | {score:.8f} |", flush=True)
    print(f"Relative improvement over best seed: {improvement:.4%}; gate >=1%: {eligible}", flush=True)
    return report


def run_stage(stage):
    folder = ROOT/f"models/ensemble_{stage}"
    if folder.exists():
        raise FileExistsError(f"Không ghi đè thí nghiệm: {folder}")
    if stage == "val":
        train = pd.read_csv(DATA/"train_split.csv", parse_dates=["date"])
        validation = pd.read_csv(DATA/"validate_split_with_zeros.csv", parse_dates=["date"])
        provenance = json.loads((DATA/"validate_split_with_zeros.provenance.json").read_text())
        if digest(DATA/"validate_split_with_zeros.csv") != provenance["output_sha256"]:
            raise ValueError("Validation khác bản 28.512 dòng gốc đã kiểm chứng")
        if len(train) != 1265907 or train.date.max() != pd.Timestamp("2017-07-14"):
            raise ValueError("Sai train_split")
        if (len(validation) != 28512 or validation.date.min() != pd.Timestamp("2017-07-15")
                or validation.date.max() != pd.Timestamp("2017-07-30")):
            raise ValueError("Sai validation gốc")
        manifest = {"seeds": list(SEEDS), "epochs_per_seed": 3,
                    "minimum_relative_improvement": MIN_RELATIVE_IMPROVEMENT,
                    "gate_predeclared_before_training": True,
                    "comparison": "ensemble vs best of the five seeds, not vs average seed",
                    "workers": 2, "torch_threads_per_worker": 2,
                    "input_sha256": {name: digest(DATA/name) for name in
                                     ("train_split.csv", "validate_split_with_zeros.csv", "holidays_events.csv", "stores.csv")},
                    "model_source_sha256": digest(ROOT/"src/model.py"),
                    "dataset_source_sha256": digest(ROOT/"src/dataset.py"),
                    "predict_source_sha256": digest(ROOT/"src/predict.py"),
                    "existing_submission_sha256": digest(ROOT/"submission.csv"),
                    "scheduler_monitor": "train_loss_mse; same fixed-3-epoch refit recipe, LR remains 5e-4",
                    "no_early_stopping": True}
    else:
        decision = json.loads((ROOT/"models/ensemble_val/metrics.json").read_text())
        if (not decision["eligible_for_final"]
                or decision["relative_improvement_over_best_seed"] < MIN_RELATIVE_IMPROVEMENT):
            raise ValueError("Không được huấn luyện final: ensemble chưa vượt rõ rệt seed tốt nhất")
        manifest = {"seeds": list(SEEDS), "epochs_per_seed": 3,
                    "validation_gate_passed": True, "validation_report_sha256": digest(ROOT/"models/ensemble_val/metrics.json"),
                    "training_csv_sha256": digest(DATA/"train_filtered.csv"),
                    "model_source_sha256": digest(ROOT/"src/model.py"),
                    "dataset_source_sha256": digest(ROOT/"src/dataset.py"),
                    "workers": 2, "torch_threads_per_worker": 2}
        if manifest["model_source_sha256"] != decision["manifest"]["model_source_sha256"]:
            raise ValueError("Kiến trúc đã thay đổi sau quyết định validation")
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder/"manifest.json", manifest)
    started = time.perf_counter()
    completed = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(train_seed, seed, stage): seed for seed in SEEDS}
        for future in as_completed(futures):
            completed.append(future.result())
            save_json(folder/"progress.json", sorted(completed, key=lambda x: x["seed"]))
    if stage == "val":
        return summarize_validation(folder, manifest, time.perf_counter()-started)
    report = {"status": "completed", "manifest": manifest,
              "checkpoints": sorted(completed, key=lambda x: x["seed"]),
              "aggregation": "mean raw log-sales before expm1 and nonnegative clip",
              "elapsed_seconds": time.perf_counter()-started}
    save_json(folder/"ensemble.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("val", "final"), default="val")
    args = parser.parse_args()
    run_stage(args.stage)

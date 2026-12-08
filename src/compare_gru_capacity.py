"""Three frozen GRU capacity trials, exclusively on the original validation.

Training: unchanged train_split through 2017-07-14. Validation: 28,512 original
rows for 2017-07-15..30, with 57 absent series routed to zero outside the GRU.
No held-out-test files, final checkpoints, predictor or submission are modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import FUTURE_FEATURE_NAMES, SalesForecastDataset, category_ids
from src.ensemble import make_forecast_dataset, forecast_raw_logs, sales_from_logs
from src.model import EncoderDecoderGRU, predict_batch
from src.train import evaluate, log_predictions, masked_log_mse, save_json


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
OUTPUT = ROOT/"models/gru_capacity_val"
RECIPES = (
    {"name": "a_hidden48_l1", "hidden_size": 48, "num_layers": 1, "dropout": .15},
    {"name": "b_hidden128_l1", "hidden_size": 128, "num_layers": 1, "dropout": .2},
    {"name": "c_hidden128_l2", "hidden_size": 128, "num_layers": 2, "dropout": .2},
)
COMMON = {"seed": 42, "stride": 2, "learning_rate": .0005, "epochs": 15,
          "patience": 3, "batch_size": 512, "embedding_size": 8, "clip_grad": 1.,
          "threads": 4, "lookback": 90, "horizon": 16, "device": "cpu",
          "lr_scheduler": "ReduceLROnPlateau", "lr_patience": 2, "lr_factor": .5,
          "min_lr": 1e-6, "scheduler_monitor": "full original validation RMSLE",
          "scheduler_threshold": 0., "scheduler_threshold_mode": "abs",
          "initialization": "from_scratch", "optimizer": "Adam"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_inputs(train, validation):
    if len(train) != 1265907 or train.date.max() != pd.Timestamp("2017-07-14"):
        raise ValueError("Training split changed")
    if len(validation) != 28512 or not validation.date.between("2017-07-15", "2017-07-30").all():
        raise ValueError("Expected original 28,512-row validation")
    if validation.id.duplicated().any() or validation.duplicated(["store_nbr", "family", "date"]).any():
        raise ValueError("Duplicate validation keys")
    if not validation.groupby(["store_nbr", "family"]).size().eq(16).all():
        raise ValueError("Every validation series must have 16 days")
    keys = set(zip(train.store_nbr, train.family))
    zero = np.array([k not in keys for k in zip(validation.store_nbr, validation.family)])
    zero_keys = set(zip(validation.loc[zero, "store_nbr"], validation.loc[zero, "family"]))
    if len(keys) != 1725 or len(zero_keys) != 57 or zero.sum() != 912 or not validation.loc[zero, "sales"].eq(0).all():
        raise ValueError("Expected 1,725 modeled series and 57 rule-zero series")
    return zero, zero_keys


def train_recipe(recipe, train, validation, training, val_dataset, zero, zero_keys, manifest):
    folder = OUTPUT/recipe["name"]
    folder.mkdir(exist_ok=False)
    seed = COMMON["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(COMMON["threads"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(training, batch_size=COMMON["batch_size"], shuffle=True,
                        generator=generator, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=COMMON["batch_size"], shuffle=False, num_workers=0)
    config = {**COMMON, **recipe}
    model_args = {"n_stores": len(training.store_to_id), "n_families": len(training.family_to_id),
                  "n_future_features": len(FUTURE_FEATURE_NAMES), "embedding_size": COMMON["embedding_size"],
                  **{k: recipe[k] for k in ("hidden_size", "num_layers", "dropout")}}
    model = EncoderDecoderGRU(**model_args)
    optimizer = torch.optim.Adam(model.parameters(), lr=COMMON["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=COMMON["lr_factor"], patience=COMMON["lr_patience"],
        min_lr=COMMON["min_lr"], threshold=0, threshold_mode="abs")
    history, best, best_epoch, stale = [], float("inf"), 0, 0
    report = {"status": "running", "config": config, "model_args": model_args,
              "train_windows": len(training), "train_rows": len(train), "validation_rows": len(validation),
              "model_series": 1725, "zero_series": 57, "history": history,
              "held_out_test_opened": False, "predict_or_submission_changed": False,
              "parameter_count": sum(p.numel() for p in model.parameters())}
    save_json(folder/"metrics.json", report)
    started = time.perf_counter()
    print(f"[{recipe['name']}] start: {model_args}; {len(training):,} windows; {len(loader)} batches/epoch", flush=True)
    for epoch in range(1, COMMON["epochs"]+1):
        model.train()
        epoch_started = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        total, count = 0., 0
        for step, batch in enumerate(loader, 1):
            mask = batch["target_mask"]
            n = int(mask.sum())
            if not n:
                continue
            if not (batch["past_days"] <= batch["cutoff_day"][:,None]).all():
                raise ValueError("Future date entered training history")
            optimizer.zero_grad()
            predicted = log_predictions(predict_batch(model, batch), batch)
            loss = masked_log_mse(predicted, batch["target_log_sales"], mask)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), COMMON["clip_grad"], error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*n
            count += n
            if step % 100 == 0:
                progress = {"epoch": epoch, "batch": step, "batches_per_epoch": len(loader),
                            "train_loss_mse_so_far": total/count,
                            "epoch_elapsed_seconds": time.perf_counter()-epoch_started}
                save_json(folder/"progress.json", progress)
                print(f"[{recipe['name']}] epoch {epoch}, batch {step}/{len(loader)}, MSE={total/count:.6f}", flush=True)
        if not count:
            raise ValueError("No observed training targets")
        train_seconds = time.perf_counter()-epoch_started
        scores, _ = evaluate(model, val_loader, torch.device("cpu"))
        if scores["observed_targets"] != 27600:
            raise ValueError("Modeled validation must include all 27,600 target rows")
        # The omitted 912 labels and rule predictions are exactly zero. Their
        # squared log error is zero, but they remain in the RMSLE denominator.
        score = float(scores["gru_rmsle"]*np.sqrt(27600/28512))
        scheduler.step(score)
        improved = score < best
        if improved:
            best, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        entry = {"epoch": epoch, "train_loss_mse": total/count, "validation_rmsle": score,
                 "learning_rate": lr, "next_learning_rate": optimizer.param_groups[0]["lr"],
                 "train_seconds": train_seconds, "elapsed_seconds": time.perf_counter()-epoch_started,
                 "stale_epochs": stale, "observed_target_occurrences": count}
        history.append(entry)
        checkpoint = {"architecture": "EncoderDecoderGRU", "model_args": model_args,
                      "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                      "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch, "config": config,
                      "validation_rmsle": score, "lookback": 90, "horizon": 16,
                      "future_feature_names": list(FUTURE_FEATURE_NAMES),
                      "store_to_id": training.store_to_id, "family_to_id": training.family_to_id,
                      "trained_series_keys": training.series_keys, "training_cutoff": "2017-07-14",
                      "torch_rng_state": torch.get_rng_state(), "loader_rng_state": generator.get_state(),
                      "numpy_rng_state": np.random.get_state(), "python_rng_state": random.getstate(),
                      "best_epoch": best_epoch, "best_rmsle": best, "stale_epochs": stale,
                      "history": history, "training_status": "completed_epoch",
                      "input_sha256": manifest["input_sha256"]}
        temporary = folder/"last_gru.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(folder/"last_gru.pt")
        if improved:
            (folder/"best_gru.pt").write_bytes((folder/"last_gru.pt").read_bytes())
        report.update(best_epoch=best_epoch, validation_rmsle=best, epochs_completed=epoch,
                      elapsed_seconds=time.perf_counter()-started)
        save_json(folder/"history.json", history)
        save_json(folder/"metrics.json", report)
        print(f"[{recipe['name']}] epoch {epoch}: MSE={total/count:.6f}; full validation={score:.8f}; "
              f"best={best:.8f} at {best_epoch}; {entry['elapsed_seconds']:.1f}s; stale={stale}/3", flush=True)
        if stale >= COMMON["patience"]:
            break
    saved = torch.load(folder/"best_gru.pt", map_location="cpu", weights_only=False)
    inference = make_forecast_dataset(train, validation, saved, pd.Timestamp("2017-07-14"), zero_keys, DATA)
    prediction = forecast_raw_logs(saved, inference, validation, zero_keys)
    prediction["sales"] = validation.sales.to_numpy()
    prediction["prediction"] = sales_from_logs(prediction.raw_log_prediction)
    prediction["zero_rule"] = zero
    actual_score = float(np.sqrt(np.mean((np.log1p(prediction.sales.to_numpy())-
                                         np.maximum(prediction.raw_log_prediction.to_numpy(), 0))**2)))
    if abs(actual_score-best) > 1e-7:
        raise ValueError("Saved checkpoint does not reproduce validation metric")
    prediction.to_csv(folder/"validation_predictions.csv", index=False)
    report.update(status="completed", validation_rmsle=actual_score,
                  mean_epoch_seconds=float(np.mean([x["elapsed_seconds"] for x in history])),
                  epoch_seconds=[x["elapsed_seconds"] for x in history],
                  checkpoint_sha256=digest(folder/"best_gru.pt"),
                  elapsed_seconds=time.perf_counter()-started,
                  stopped_reason="patience_3" if stale >= 3 else "maximum_15_epochs")
    save_json(folder/"metrics.json", report)
    return report


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite experiment: {OUTPUT}")
    train = pd.read_csv(DATA/"train_split.csv", parse_dates=["date"])
    validation = pd.read_csv(DATA/"validate_split_with_zeros.csv", parse_dates=["date"])
    zero, zero_keys = validate_inputs(train, validation)
    previous = json.loads((ROOT/"models/ensemble_val/metrics.json").read_text())
    hashes = {name: digest(DATA/name) for name in ("train_split.csv", "validate_split_with_zeros.csv", "holidays_events.csv", "stores.csv")}
    if hashes != previous["manifest"]["input_sha256"]:
        raise ValueError("Data differs from the previous 0.4020 comparison")
    manifest = {"configs": list(RECIPES), "common": COMMON, "input_sha256": hashes,
                "baseline_gru_rmsle": .4020, "baseline_note": "rounded previous five-seed ensemble 0.40197763; current trials are single seed 42",
                "train_end": "2017-07-14", "validation_start": "2017-07-15", "validation_end": "2017-07-30",
                "validation_rows": 28512, "execution": "sequential, same CPU and 4 threads",
                "protected_sha256": {name: digest(ROOT/name) for name in
                    ("src/model.py", "src/dataset.py", "src/predict.py", "submission.csv", "models/final/gru_final.pt")}}
    OUTPUT.mkdir()
    save_json(OUTPUT/"manifest.json", manifest)
    store_ids, family_ids = category_ids(train)
    options = {"holidays_events": DATA/"holidays_events.csv", "stores": DATA/"stores.csv",
               "store_to_id": store_ids, "family_to_id": family_ids, "lookback": 90, "horizon": 16}
    training = SalesForecastDataset(train, stride=2, **options)
    modeled_validation = validation.loc[~zero]
    val_dataset = SalesForecastDataset(pd.concat([train, modeled_validation], ignore_index=True),
                                       cutoffs=[pd.Timestamp("2017-07-14")], **options)
    assert len(val_dataset.series_keys) == 1725
    assert max(training._date_days[training.sample_cutoff_indices+16]) <= (pd.Timestamp("2017-07-14")-pd.Timestamp("1970-01-01")).days
    reports = []
    for recipe in RECIPES:
        reports.append(train_recipe(recipe, train, validation, training, val_dataset, zero, zero_keys, manifest))
        for name, expected in manifest["protected_sha256"].items():
            if digest(ROOT/name) != expected:
                raise ValueError(f"Protected file changed: {name}")
        for name, expected in hashes.items():
            if digest(DATA/name) != expected:
                raise ValueError(f"Data changed: {name}")
        rows = [{"configuration": r["config"]["name"], "best_epoch": r["best_epoch"],
                 "validation_rmsle": r["validation_rmsle"], "mean_epoch_seconds": r["mean_epoch_seconds"],
                 "epochs_completed": r["epochs_completed"]} for r in reports]
        pd.DataFrame(rows).to_csv(OUTPUT/"comparison.csv", index=False)
        save_json(OUTPUT/"metrics.json", {"status": "completed" if len(reports) == 3 else "running",
                  "manifest": manifest, "results": rows, "held_out_test_opened": False,
                  "predict_or_submission_changed": False})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

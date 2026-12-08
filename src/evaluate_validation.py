"""Score a fixed 16-day validation CSV, including zeros, without reading test."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import DATA_DIR
from src.dataset import SalesForecastDataset
from src.model import EncoderDecoderGRU
from src.train import evaluate, save_json


def evaluate_validation(checkpoint_path, validation_path, data_dir=DATA_DIR,
                        output_dir=None, batch_size=512, threads=4):
    """Histories always come from train_split; validation sales are targets only."""
    torch.set_num_threads(threads)
    checkpoint_path, validation_path, data_dir = map(Path, (checkpoint_path, validation_path, data_dir))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["architecture"] != "EncoderDecoderGRU":
        raise ValueError("Checkpoint phải là encoder-decoder GRU 90 -> 16")
    train = pd.read_csv(data_dir / "train_split.csv", parse_dates=["date"])
    validation = pd.read_csv(validation_path, parse_dates=["date"])
    cutoff = train.date.max()
    if (validation.empty or validation.sales.isna().any()
            or not validation.date.between(cutoff+pd.Timedelta(days=1), cutoff+pd.Timedelta(days=16)).all()
            or validation.date.min() != cutoff+pd.Timedelta(days=1)
            or validation.date.max() != cutoff+pd.Timedelta(days=16)):
        raise ValueError("Validation phải có nhãn và thuộc đúng 16 ngày sau train")
    if str(cutoff.date()) != checkpoint["training_cutoff"]:
        raise ValueError("Ngày cắt không khớp checkpoint")
    dataset = SalesForecastDataset(
        pd.concat([train, validation], ignore_index=True),
        data_dir / "holidays_events.csv", data_dir / "stores.csv", cutoffs=[cutoff],
        lookback=checkpoint["lookback"], horizon=checkpoint["horizon"],
        store_to_id=checkpoint["store_to_id"], family_to_id=checkpoint["family_to_id"],
    )
    model = EncoderDecoderGRU(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, records = evaluate(model, DataLoader(dataset, batch_size=batch_size), "cpu", collect=True)
    if metrics["observed_targets"] != len(validation):
        raise ValueError("Có dòng validation bị bỏ sót")
    predictions = pd.DataFrame(records)
    predictions["store_nbr"] = predictions.store_id.map({v: k for k, v in checkpoint["store_to_id"].items()})
    predictions["family"] = predictions.family_id.map({v: k for k, v in checkpoint["family_to_id"].items()})
    predictions = validation.merge(
        predictions.drop(columns=["store_id", "family_id"]),
        on=["store_nbr", "family", "date"], how="left", validate="one_to_one",
    )
    if predictions[["gru_log_sales", "naive_log_sales"]].isna().any().any():
        raise ValueError("Thiếu dự báo validation")
    predictions["prediction"] = np.expm1(predictions.gru_log_sales)
    predictions["baseline_prediction"] = np.expm1(predictions.naive_log_sales)
    trained_keys = set(zip(train.store_nbr, train.family))
    predictions["series_seen_in_training"] = [
        key in trained_keys for key in zip(predictions.store_nbr, predictions.family)
    ]
    actual_log = np.log1p(predictions.sales)
    group_metrics = {}
    for label, mask in (("zeros", predictions.sales.eq(0)), ("positive", predictions.sales.gt(0))):
        group_metrics[label] = {
            "rows": int(mask.sum()),
            "gru_rmsle": float(np.sqrt(((actual_log[mask]-predictions.loc[mask, "gru_log_sales"])**2).mean())) if mask.any() else None,
            "baseline_rmsle": float(np.sqrt(((actual_log[mask]-predictions.loc[mask, "naive_log_sales"])**2).mean())) if mask.any() else None,
        }
    cohorts = {}
    for label, mask in (("all", pd.Series(True, index=predictions.index)),
                        ("trained_series", predictions.series_seen_in_training),
                        ("untrained_series", ~predictions.series_seen_in_training)):
        part = predictions.loc[mask]
        cohorts[label] = {
            "series": int(part[["store_nbr", "family"]].drop_duplicates().shape[0]),
            "rows": len(part), "zero_target_rows": int(part.sales.eq(0).sum()),
            "gru_rmsle": float(np.sqrt(((actual_log[mask]-part.gru_log_sales)**2).mean())) if len(part) else None,
            "baseline_rmsle": float(np.sqrt(((actual_log[mask]-part.naive_log_sales)**2).mean())) if len(part) else None,
            "gru_positive_prediction_rows": int(part.prediction.gt(0).sum()),
            "gru_zero_prediction_rows": int(part.prediction.eq(0).sum()),
            "gru_prediction_min": float(part.prediction.min()) if len(part) else None,
            "gru_prediction_max": float(part.prediction.max()) if len(part) else None,
            "baseline_positive_prediction_rows": int(part.baseline_prediction.gt(0).sum()),
        }
    cold_history_audit = []
    for i, s in enumerate(dataset.sample_series):
        key = dataset.series_keys[s]
        if key not in trained_keys:
            sample = dataset[i]
            cold_history_audit.append({
                "store_nbr": int(key[0]), "family": str(key[1]),
                "observed_past_days": int(sample["past_mask"].sum()),
                "mean": float(sample["mean"].item()), "scale": float(sample["scale"].item()),
            })
    report = {
        "checkpoint": str(checkpoint_path), "validation_file": str(validation_path),
        "checkpoint_epoch": checkpoint["epoch"], "model_args": checkpoint["model_args"],
        **metrics, "by_target_group": group_metrics, "cohorts": cohorts,
        "untrained_series_history_audit": cold_history_audit,
        "untrained_series_gru_policy": "same checkpoint forward pass, known store/family embeddings, no per-series zero override; negative predicted log-sales clipped at zero for every series",
        "untrained_series_baseline_policy": "repeat last 7 calendar days; missing lags fall back to past mean log-sales, which is zero for empty history",
        "validation_sha256": hashlib.sha256(validation_path.read_bytes()).hexdigest(),
        "history_source": "train_split.csv only; no validation labels in history or normalization",
    }
    output = Path(output_dir) if output_dir else checkpoint_path.parent / validation_path.stem
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "metrics.json", report)
    predictions.to_csv(output / "predictions.csv", index=False)
    print(f"{validation_path.name}: rows={len(validation):,}; zeros={group_metrics['zeros']['rows']:,}; "
          f"GRU={metrics['gru_rmsle']:.6f}; seasonal naive={metrics['baseline_rmsle']:.6f}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    evaluate_validation(args.checkpoint, args.validation_file, args.data_dir,
                        args.output_dir, args.batch_size, args.threads)

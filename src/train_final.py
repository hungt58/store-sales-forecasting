"""Final full-data refit: fixed GRU settings, exactly 3 epochs, no holdout.

All model/optimizer settings are taken from the stride-2 training recipe.
Weights are initialized from scratch (default seed 42). The previous checkpoint
provides architecture/ID/config metadata only. No validation/test scoring.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import FUTURE_FEATURE_NAMES, SalesForecastDataset
from src.model import EncoderDecoderGRU, predict_batch
from src.train import log_predictions, masked_log_mse, save_json, to_device


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "models/gru_90x16_stride2_plateau_20261130/best_gru.pt"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_final(data_path, expected_rows, output=ROOT / "models/final", *,
                seed=42, training_end="2017-08-15", threads=4):
    data_path, output = Path(data_path), Path(output)
    if output.exists():
        raise FileExistsError(f"Thư mục đầu ra đã tồn tại; không ghi đè: {output}")
    frame = pd.read_csv(data_path, parse_dates=["date"])
    if len(frame) != expected_rows:
        raise ValueError(f"Số dòng {len(frame):,} không khớp {expected_rows:,}")
    if frame.date.min() != pd.Timestamp("2015-06-01") or frame.date.max() != pd.Timestamp(training_end):
        raise ValueError(f"Tập refit phải từ 2015-06-01 đến hết {training_end}")
    reference = torch.load(REFERENCE, map_location="cpu", weights_only=False)
    recipe = reference["config"]
    required = {"stride": 2, "learning_rate": .0005, "hidden_size": 48,
                "embedding_size": 8, "dropout": .15, "num_layers": 1,
                "batch_size": 512, "seed": 42, "clip_grad": 1., "threads": 4,
                "lr_scheduler": "plateau", "lr_patience": 2, "lr_factor": .5,
                "min_lr": 1e-6}
    for key, value in required.items():
        if recipe[key] != value:
            raise ValueError(f"Cấu hình tham chiếu không khớp: {key}")
    required.update(seed=seed, threads=threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    # Preserve the same CPU execution path used for the selected checkpoint.
    device = torch.device("cpu")
    data_dir = ROOT / "data"
    dataset = SalesForecastDataset(
        frame, data_dir / "holidays_events.csv", data_dir / "stores.csv",
        lookback=90, horizon=16, stride=2,
        store_to_id=reference["store_to_id"], family_to_id=reference["family_to_id"],
    )
    loader = DataLoader(dataset, batch_size=512, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    # Deliberately do not load the reference weights or optimizer state.
    model_args = reference["model_args"]
    model = EncoderDecoderGRU(**model_args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=.5, patience=2,
        threshold=0, threshold_mode="abs", min_lr=1e-6,
    )
    config = {
        **required, "epochs": 3, "early_stopping": False, "lookback": 90,
        "horizon": 16, "device": "cpu", "initialization": "from_scratch",
        "scheduler_monitor": "train_loss_mse", "scheduler_mode": "min",
        "scheduler_threshold": 0, "scheduler_threshold_mode": "abs",
        "optimizer": "Adam", "weight_decay": 0., "betas": [.9, .999], "eps": 1e-8,
        "loss": "observed-target MSE on unnormalized log1p(sales)",
        "checkpoint_selection": "fixed final epoch 3; no model selection or holdout evaluation",
    }
    report = {
        "status": "running", "architecture": "EncoderDecoderGRU", "model_args": model_args,
        "config": config, "data_file": str(data_path), "rows": len(frame),
        "series": len(dataset.series_keys), "train_windows": len(dataset),
        "date_min": str(frame.date.min().date()), "date_max": str(frame.date.max().date()),
        "reference_recipe": str(REFERENCE), "reference_weights_loaded": False,
        "input_sha256": {"training_csv": digest(data_path),
                         "holidays_events.csv": digest(data_dir / "holidays_events.csv"),
                         "stores.csv": digest(data_dir / "stores.csv")},
        "model_source_sha256": digest(ROOT / "src/model.py"),
        "dataset_source_sha256": digest(ROOT / "src/dataset.py"),
        "data_provenance": str(data_dir / "train_filtered_final.provenance.json") if training_end == "2017-08-15" else None,
        "zero_sales_rows": int(frame.sales.eq(0).sum()),
        "torch_version": torch.__version__, "history": [],
        "holdout_evaluation_performed": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "metrics.json", report)
    started = time.perf_counter()
    print(f"[seed {seed}] Refit: rows={len(frame):,}; series={len(dataset.series_keys):,}; "
          f"windows={len(dataset):,}; 3 epochs; no early stopping", flush=True)
    for epoch in range(1, 4):
        model.train()
        epoch_start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        total, count, optimizer_steps = 0., 0, 0
        for step, raw in enumerate(loader, 1):
            batch = to_device(raw, device)
            mask = batch["target_mask"]
            n = int(mask.sum())
            if not n:
                continue
            optimizer.zero_grad()
            predicted_log = log_predictions(predict_batch(model, batch), batch)
            loss = masked_log_mse(predicted_log, batch["target_log_sales"], mask)
            if not torch.isfinite(loss):
                raise FloatingPointError("Train loss không hữu hạn")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*n
            count += n
            optimizer_steps += 1
            if step % 100 == 0:
                print(f"[seed {seed}] Epoch {epoch}/3, batch {step}/{len(loader)}: "
                      f"train MSE={total/count:.6f}", flush=True)
        if not count:
            raise ValueError("Không có nhãn huấn luyện")
        mse = total/count
        scheduler.step(mse)
        next_lr = optimizer.param_groups[0]["lr"]
        if next_lr != 5e-4:
            raise RuntimeError("LR thay đổi ngoài lịch 3 epoch đã cố định")
        entry = {"epoch": epoch, "train_loss_mse": mse, "train_log_rmse": float(np.sqrt(mse)),
                 "learning_rate": lr, "next_learning_rate": next_lr,
                 "observed_target_occurrences": count, "optimizer_steps": optimizer_steps,
                 "elapsed_seconds": time.perf_counter()-epoch_start}
        report["history"].append(entry)
        report["epochs_completed"] = epoch
        report["elapsed_seconds"] = time.perf_counter()-started
        report["status"] = "completed" if epoch == 3 else "running"
        checkpoint = {
            "architecture": "EncoderDecoderGRU", "model_args": model_args,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch,
            "config": config, "lookback": 90, "horizon": 16,
            "store_to_id": reference["store_to_id"], "family_to_id": reference["family_to_id"],
            "trained_series_keys": [(int(store), str(family)) for store, family in dataset.series_keys],
            "future_feature_names": list(FUTURE_FEATURE_NAMES),
            "training_cutoff": training_end, "input_sha256": report["input_sha256"],
            "normalization": reference["normalization"],
            "torch_rng_state": torch.get_rng_state(),
            "loader_rng_state": loader.generator.get_state(),
            "training_status": report["status"],
        }
        temporary = output / "gru_final.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(output / "gru_final.pt")
        save_json(output / "metrics.json", report)
        print(f"[seed {seed}] Epoch {epoch}/3 complete: train MSE={mse:.6f}; "
              f"train log RMSE={np.sqrt(mse):.6f}; LR={lr:g}", flush=True)
    report["checkpoint"] = str(output / "gru_final.pt")
    report["checkpoint_sha256"] = digest(output / "gru_final.pt")
    save_json(output / "metrics.json", report)
    print(f"[seed {seed}] Completed exactly 3 epochs. Checkpoint: {output / 'gru_final.pt'}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/train_filtered.csv")
    parser.add_argument("--expected-rows", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/final")
    args = parser.parse_args()
    train_final(args.data_file, args.expected_rows, args.output_dir)

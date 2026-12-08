"""Train a global one-step GRU and evaluate recursive fixed-origin forecasts."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import DATA_DIR, SPLIT_FILES, load_splits
from src.features import FEATURE_NAMES, build_panel
from src.metrics import rmsle
from src.models import SalesGRU


class WindowDataset(Dataset):
    def __init__(self, panel, lookback, max_samples=0, seed=42):
        self.panel = panel
        self.lookback = lookback
        s, d = np.nonzero(panel.observed[:, lookback:panel.train_end])
        self.series = s
        self.days = d + lookback
        self.available_samples = len(s)
        if not len(s):
            raise ValueError("Không đủ lịch sử train cho lookback đã chọn")
        if max_samples and max_samples < len(s):
            chosen = np.random.default_rng(seed).choice(len(s), max_samples, replace=False)
            self.series = self.series[chosen]
            self.days = self.days[chosen]

    def __len__(self):
        return len(self.series)

    def __getitem__(self, index):
        s, d = self.series[index], self.days[index]
        p = self.panel
        return (p.features[s, d-self.lookback:d], p.features[s, d, 2:],
                p.store_indices[s], p.family_indices[s],
                p.features[s, d, 0], p.scale[s, 0])


@torch.no_grad()
def recursive_forecast(model, panel, start, end, lookback, device, batch_size=512):
    """No target sales from [start, end) can enter the forecast history."""
    model.eval()
    values = panel.features.copy()
    values[:, start:, :2] = 0  # erase actual future sales AND availability
    result = np.full(panel.observed.shape, np.nan, dtype=np.float32)
    for day in range(start, end):
        for left in range(0, len(panel.keys), batch_size):
            right = min(left + batch_size, len(panel.keys))
            def tensor(array):
                return torch.as_tensor(array, device=device)
            prediction = model(
                tensor(values[left:right, day-lookback:day]),
                tensor(values[left:right, day, 2:]),
                tensor(panel.store_indices[left:right]),
                tensor(panel.family_indices[left:right]),
            ).cpu().numpy()
            logs = np.maximum(prediction * panel.scale[left:right, 0]
                              + panel.mean[left:right, 0], 0)
            if not np.isfinite(logs).all() or (logs > 80).any():
                raise FloatingPointError("Dự báo không ổn định; giảm learning rate")
            result[left:right, day] = logs
            values[left:right, day, 0] = (logs - panel.mean[left:right, 0]) / panel.scale[left:right, 0]
            values[left:right, day, 1] = 1
    return result


def seasonal_forecast(panel, start, end):
    """Repeat sales from 7 calendar days earlier, recursively; mean fallback."""
    result = panel.log_sales.copy()
    result[:, start:] = np.nan
    for day in range(start, end):
        lag = result[:, day-7] if day >= 7 else np.full(len(panel.keys), np.nan)
        result[:, day] = np.where(np.isfinite(lag), lag, panel.mean[:, 0])
    return result


def score(frame, panel, log_predictions):
    s, d = panel.positions(frame)
    predicted_sales = np.expm1(log_predictions[s, d].astype(np.float64))
    if not np.isfinite(predicted_sales).all() or (predicted_sales < 0).any():
        raise FloatingPointError("Dự báo thiếu hoặc không hữu hạn")
    return rmsle(frame.sales, predicted_sales), predicted_sales


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    output = args.output_dir or Path("outputs") / datetime.now().strftime("gru_%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    train, validate, test = load_splits(args.data_dir)
    panel = build_panel(train, validate, test)
    dataset = WindowDataset(panel, args.lookback, args.max_train_samples, args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    print(f"Device: {device}; train windows: {len(dataset):,}/{dataset.available_samples:,}; "
          f"series: {len(panel.keys):,}", flush=True)
    model_args = dict(n_stores=int(panel.store_indices.max())+1,
                      n_families=int(panel.family_indices.max())+1,
                      n_features=len(FEATURE_NAMES), hidden_size=args.hidden_size)
    model = SalesGRU(**model_args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_score = float("inf")
    best_state = None
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        squared_error, n = 0.0, 0
        for batch_index, batch in enumerate(loader, start=1):
            x, current, store, family, target, scale = [t.to(device) for t in batch]
            optimizer.zero_grad()
            predicted = model(x, current, store, family)
            # Optimize MSE in log1p(sales) units, equivalent to squared RMSLE.
            loss = (((predicted - target) * scale) ** 2).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss không hữu hạn")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            squared_error += loss.item() * len(target)
            n += len(target)
            if batch_index % 200 == 0:
                print(f"  Epoch {epoch}, batch {batch_index}/{len(loader)}: "
                      f"train log RMSE={np.sqrt(squared_error/n):.5f}", flush=True)
        logs = recursive_forecast(model, panel, panel.train_end, panel.validation_end,
                                  args.lookback, device, args.batch_size)
        val_score, _ = score(validate, panel, logs)
        history.append(dict(epoch=epoch, train_log_rmse=float(np.sqrt(squared_error/n)),
                            validation_rmsle=float(val_score)))
        print(f"Epoch {epoch}/{args.epochs}: train log RMSE={np.sqrt(squared_error/n):.5f}, "
              f"validation RMSLE={val_score:.5f}", flush=True)
        if val_score < best_score:
            best_score, best_epoch = val_score, epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= args.patience:
            print("Early stopping", flush=True)
            break
    model.load_state_dict(best_state)
    # At the test origin, validation sales are now past observed history.
    val_logs = recursive_forecast(model, panel, panel.train_end, panel.validation_end,
                                 args.lookback, device, args.batch_size)
    test_logs = recursive_forecast(model, panel, panel.validation_end, len(panel.dates),
                                  args.lookback, device, args.batch_size)
    val_score, val_predictions = score(validate, panel, val_logs)
    test_score, test_predictions = score(test, panel, test_logs)
    baseline_val, _ = score(validate, panel, seasonal_forecast(panel, panel.train_end, panel.validation_end))
    baseline_test, _ = score(test, panel, seasonal_forecast(panel, panel.validation_end, len(panel.dates)))
    for name, frame, predictions in (("validate", validate, val_predictions),
                                      ("test", test, test_predictions)):
        result = frame[["id", "date", "store_nbr", "family", "sales"]].copy()
        result["prediction"] = predictions
        result.to_csv(output / f"{name}_predictions.csv", index=False)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "model_args": model_args, "feature_names": FEATURE_NAMES,
        "lookback": args.lookback, "series_keys": panel.keys,
        "sales_log_mean": panel.mean, "sales_log_scale": panel.scale,
        "promotion_log_mean": panel.promo_mean, "promotion_log_scale": panel.promo_scale,
        "store_indices": panel.store_indices, "family_indices": panel.family_indices,
        "best_epoch": best_epoch,
    }, output / "best_gru.pt")
    metrics = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": str(device), "torch_version": torch.__version__,
        "best_epoch": best_epoch, "train_windows_available": dataset.available_samples,
        "train_windows_used": len(dataset), "history": history,
        "validation_rmsle": float(val_score), "test_rmsle": float(test_score),
        "seasonal_naive_validation_rmsle": float(baseline_val),
        "seasonal_naive_test_rmsle": float(baseline_test),
        "rows": {name: len(frame) for name, frame in
                 (("train", train), ("validate", validate), ("test", test))},
        "evaluation": "fixed-origin recursive; all rows scored; test history includes observed validation; weights/scalers fit on train only",
        "input_sha256": {name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
                         for name in SPLIT_FILES},
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"output": str(output), "validation_rmsle": val_score,
                      "test_rmsle": test_score, "baseline_test_rmsle": baseline_test}, indent=2), flush=True)
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lookback", type=int, default=28)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-train-samples", type=int, default=0,
                        help="0 uses every training window; positive values sample once with seed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if min(args.lookback, args.epochs, args.batch_size, args.hidden_size,
           args.learning_rate, args.patience, args.threads) <= 0 or args.max_train_samples < 0:
        parser.error("Các tham số phải dương; max-train-samples có thể bằng 0")
    return args


if __name__ == "__main__":
    run(parse_args())

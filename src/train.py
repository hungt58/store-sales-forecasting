"""Train the 90 -> 16 GRU; exit with code 2 if validation loses to naive-7."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import DATA_DIR, REQUIRED_COLUMNS
from src.dataset import EPOCH, FUTURE_FEATURE_NAMES, SalesForecastDataset, category_ids
from src.model import EncoderDecoderGRU, predict_batch


def log_predictions(normalized, batch):
    """Undo each sample's past-only normalization; do not clip during training."""
    return normalized * batch["scale"][:, None, :] + batch["mean"][:, None, :]


def masked_log_mse(predicted_log, target_log, mask):
    """MSE in original log1p(sales) units, weighted per observed target day."""
    if not mask.any():
        raise ValueError("Batch không có nhãn quan sát được")
    error = predicted_log[mask] - target_log[mask]
    return error.square().mean()


def seasonal_naive(batch):
    """Repeat the last seven calendar days for all 16 steps.

    If a day in the last week is missing, use that sample's observed-past
    mean log-sales. Never borrow validation sales to fill a missing lag.
    """
    if batch["past_sales"].size(1) < 7:
        raise ValueError("Seasonal naive cần ít nhất 7 vị trí lịch sử")
    past_logs = log_predictions(batch["past_sales"], batch)
    week = torch.where(batch["past_mask"][:, -7:], past_logs[:, -7:],
                       batch["mean"][:, None, :])
    indices = torch.arange(batch["future_known"].size(1), device=week.device) % 7
    return week[:, indices].clamp_min(0)


def to_device(batch, device):
    return {name: value.to(device) for name, value in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, collect=False):
    """Micro RMSLE on all observed validation rows at one fixed cutoff."""
    model.eval()
    gru_sse, naive_sse, count = 0.0, 0.0, 0
    records = []
    for raw in loader:
        batch = to_device(raw, device)
        predicted = log_predictions(predict_batch(model, batch), batch).clamp_min(0)
        baseline = seasonal_naive(batch)
        mask = batch["target_mask"]
        target = batch["target_log_sales"]
        if not torch.isfinite(predicted).all():
            raise FloatingPointError("Dự báo GRU không hữu hạn")
        gru_sse += (predicted[mask].double() - target[mask].double()).square().sum().item()
        naive_sse += (baseline[mask].double() - target[mask].double()).square().sum().item()
        count += int(mask.sum())
        if collect:
            for i in range(len(raw["store_id"])):
                valid = raw["target_mask"][i, :, 0].numpy()
                for j in np.flatnonzero(valid):
                    records.append({
                        "store_id": raw["store_id"][i].item(),
                        "family_id": raw["family_id"][i].item(),
                        "date": EPOCH + pd.Timedelta(days=raw["future_days"][i, j].item()),
                        "gru_log_sales": predicted[i, j, 0].item(),
                        "naive_log_sales": baseline[i, j, 0].item(),
                    })
    if count == 0:
        raise ValueError("Validation không có nhãn")
    return {"gru_rmsle": float(np.sqrt(gru_sse/count)),
            "baseline_rmsle": float(np.sqrt(naive_sse/count)),
            "observed_targets": count}, records


def load_training_data(data_dir):
    """Read train/validation only. Final test is not opened by this trainer."""
    frames = []
    for name in ("train_split.csv", "validate_split.csv"):
        frame = pd.read_csv(data_dir / name, parse_dates=["date"])
        if frame.empty or not REQUIRED_COLUMNS <= set(frame):
            raise ValueError(f"{name}: rỗng hoặc thiếu cột")
        frame["date"] = pd.to_datetime(frame.date, errors="raise")
        if frame.date.isna().any():
            raise ValueError(f"{name}: ngày bị thiếu")
        frames.append(frame)
    train, validate = frames
    cutoff = train.date.max()
    if not (validate.date.min() == cutoff + pd.Timedelta(days=1)
            and validate.date.max() == cutoff + pd.Timedelta(days=16)):
        raise ValueError("Validation phải nằm trong đúng 16 ngày ngay sau train")
    return train, validate


def save_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    output = args.output_dir or Path("models") / datetime.now().strftime("gru_90x16_%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    train, validate = load_training_data(args.data_dir)
    store_ids, family_ids = category_ids(train)
    options = dict(holidays_events=args.data_dir / "holidays_events.csv",
                   stores=args.data_dir / "stores.csv", store_to_id=store_ids,
                   family_to_id=family_ids, lookback=90, horizon=16)
    training = SalesForecastDataset(train, stride=args.stride, **options)
    validation = SalesForecastDataset(pd.concat([train, validate], ignore_index=True),
                                      cutoffs=[train.date.max()], **options)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                              generator=generator, num_workers=0)
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model_args = dict(n_stores=len(store_ids), n_families=len(family_ids),
                      n_future_features=len(FUTURE_FEATURE_NAMES), hidden_size=args.hidden_size,
                      embedding_size=args.embedding_size, num_layers=args.num_layers,
                      dropout=args.dropout)
    model = EncoderDecoderGRU(**model_args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = None
    if getattr(args, "lr_scheduler", "none") == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=args.lr_factor, patience=args.lr_patience,
            threshold=0, threshold_mode="abs", min_lr=args.min_lr,
        )
    initial, _ = evaluate(model, val_loader, device)
    if initial["observed_targets"] != len(validate):
        raise ValueError("Số nhãn validation không khớp CSV; không được bỏ sót dòng")
    baseline = initial["baseline_rmsle"]
    print(f"Device={device}; train windows={len(training):,}; stride={args.stride}; "
          f"validation targets={len(validate):,}", flush=True)
    print(f"Seasonal naive validation RMSLE={baseline:.6f}", flush=True)
    print(f"Before training GRU validation RMSLE={initial['gru_rmsle']:.6f}", flush=True)
    best, best_epoch, stale = float("inf"), 0, 0
    history = []
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    for epoch in range(1, args.epochs+1):
        model.train()
        epoch_started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        loss_total, count = 0.0, 0
        for step, raw in enumerate(train_loader, 1):
            batch = to_device(raw, device)
            mask = batch["target_mask"]
            n = int(mask.sum())
            if not n:
                continue
            optimizer.zero_grad()
            predicted = log_predictions(predict_batch(model, batch), batch)
            loss = masked_log_mse(predicted, batch["target_log_sales"], mask)
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss không hữu hạn; dừng huấn luyện")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad, error_if_nonfinite=True)
            optimizer.step()
            loss_total += loss.item() * n
            count += n
            if step % 100 == 0:
                print(f"  Epoch {epoch}, batch {step}/{len(train_loader)}: "
                      f"train log RMSE={np.sqrt(loss_total/count):.6f}", flush=True)
        if not count:
            raise ValueError("Train không có nhãn quan sát được")
        metrics, _ = evaluate(model, val_loader, device)
        score = metrics["gru_rmsle"]
        if scheduler is not None:
            scheduler.step(score)
        next_lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss_mse": float(loss_total/count),
                        "train_log_rmse": float(np.sqrt(loss_total/count)),
                        "validation_rmsle": score, "learning_rate": learning_rate,
                        "next_learning_rate": next_lr,
                        "elapsed_seconds": time.perf_counter()-epoch_started})
        print(f"Epoch {epoch}/{args.epochs}: train MSE={loss_total/count:.6f}; train log RMSE={np.sqrt(loss_total/count):.6f}; "
              f"GRU validate={score:.6f}; naive validate={baseline:.6f}", flush=True)
        if next_lr != learning_rate:
            print(f"ReduceLROnPlateau: lr {learning_rate:g} -> {next_lr:g}", flush=True)
        if score < best:
            best, best_epoch, stale = score, epoch, 0
            torch.save({
                "architecture": "EncoderDecoderGRU", "model_args": model_args,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "validation_rmsle": score, "baseline_validation_rmsle": baseline,
                "config": config, "lookback": 90, "horizon": 16,
                "future_feature_names": list(FUTURE_FEATURE_NAMES),
                "store_to_id": {int(k): int(v) for k, v in store_ids.items()},
                "family_to_id": {str(k): int(v) for k, v in family_ids.items()},
                "normalization": "per sample, observed past 90 days only; ddof=0; constant scale=1",
                "training_cutoff": str(train.date.max().date()),
            }, output / "best_gru.pt")
        else:
            stale += 1
        save_json(output / "history.json", history)
        if stale >= args.patience:
            print(f"Early stopping: {stale} epoch không cải thiện", flush=True)
            break

    # Reload the saved best model before the final comparison/export.
    checkpoint = torch.load(output / "best_gru.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    final, records = evaluate(model, val_loader, device, collect=True)
    if abs(final["gru_rmsle"]-best) > 1e-7:
        raise RuntimeError("Checkpoint không tái lập được validation score")
    predictions = pd.DataFrame(records)
    predictions["store_nbr"] = predictions.store_id.map({v: k for k, v in store_ids.items()})
    predictions["family"] = predictions.family_id.map({v: k for k, v in family_ids.items()})
    predictions = validate.merge(predictions.drop(columns=["store_id", "family_id"]),
                                 on=["store_nbr", "family", "date"], how="left", validate="one_to_one")
    if predictions[["gru_log_sales", "naive_log_sales"]].isna().any().any():
        raise RuntimeError("Thiếu dự báo cho dòng validation")
    predictions["prediction"] = np.expm1(predictions.gru_log_sales)
    predictions["baseline_prediction"] = np.expm1(predictions.naive_log_sales)
    predictions.to_csv(output / "validate_predictions.csv", index=False)
    passed = final["gru_rmsle"] < final["baseline_rmsle"]
    target_logs = np.log1p(predictions.sales)
    predictions["gru_squared_log_error"] = (target_logs-predictions.gru_log_sales)**2
    predictions["naive_squared_log_error"] = (target_logs-predictions.naive_log_sales)**2
    by_family = predictions.groupby("family")[["gru_squared_log_error", "naive_squared_log_error"]].mean()
    by_family["excess_mse"] = by_family.gru_squared_log_error - by_family.naive_squared_log_error
    report = {
        "status": "passed" if passed else "failed_baseline_gate", "config": config,
        "architecture": "EncoderDecoderGRU", "best_epoch": best_epoch,
        "validation_rmsle": final["gru_rmsle"], "baseline_validation_rmsle": baseline,
        "validation_targets": final["observed_targets"], "train_windows": len(training),
        "history": history, "elapsed_seconds": time.perf_counter()-started,
        "device": str(device), "torch_version": torch.__version__,
        "evaluation": "fixed origin at last train day; all validation rows; no validation targets in encoder/decoder or normalization",
        "baseline_missing_lag": "observed past-90-day mean log-sales (or zero for empty history)",
        "worst_families_vs_baseline": by_family.sort_values("excess_mse", ascending=False).head(5).reset_index().to_dict("records"),
        "input_sha256": {name: hashlib.sha256((args.data_dir/name).read_bytes()).hexdigest()
                         for name in ("train_split.csv", "validate_split.csv", "holidays_events.csv", "stores.csv")},
    }
    save_json(output / "metrics.json", report)
    print(f"Best checkpoint: {output / 'best_gru.pt'}", flush=True)
    print(f"Best GRU validate RMSLE={final['gru_rmsle']:.6f}; seasonal naive={baseline:.6f}", flush=True)
    if passed:
        print("PASS: GRU tốt hơn seasonal naive trên validation.", flush=True)
    else:
        print("FAIL: Dừng vì GRU không vượt baseline. Không thay đổi kiến trúc hoặc tự huấn luyện lại.", flush=True)
        print(f"Best epoch={best_epoch}; train log RMSE={history[best_epoch-1]['train_log_rmse']:.6f}; "
              "xem history.json và worst_families_vs_baseline trong metrics.json để xác định vùng lỗi. "
              "Các điểm số này chưa đủ để kết luận duy nhất một nguyên nhân tối ưu hóa hay tổng quát hóa.", flush=True)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--embedding-size", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--lr-scheduler", choices=("none", "plateau"), default="none")
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--stride", type=int, default=7,
                        help="Calendar days between overlapping train origins; 1 uses all daily origins")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.hidden_size, args.embedding_size,
           args.num_layers, args.clip_grad, args.learning_rate, args.stride, args.threads) <= 0:
        parser.error("Tham số kích thước, learning rate và gradient clipping phải dương")
    if not 0 <= args.dropout < 1:
        parser.error("dropout phải trong [0, 1)")
    if args.lr_patience < 0 or not 0 < args.lr_factor < 1 or not 0 < args.min_lr <= args.learning_rate:
        parser.error("Cấu hình ReduceLROnPlateau không hợp lệ")
    return args


if __name__ == "__main__":
    result = run(parse_args())
    if result["status"] != "passed":
        raise SystemExit(2)

"""One frozen test evaluation of the stride-2 epoch-3 GRU. No training.

The output directory is an exclusive evaluation receipt: an existing directory
blocks a second run. Histories: filtered train + full observed raw validation.
Test sales are removed from model inputs; original labels are used for scoring
only after every prediction has been saved. The zero rule is a separate column.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import SalesForecastDataset, EPOCH
from src.model import EncoderDecoderGRU, predict_batch
from src.train import log_predictions, seasonal_naive, save_json


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUN = ROOT / "models/gru_90x16_stride2_plateau_20261130"
OUTPUT = RUN / "test_raw_28512_once"
EXPECTED_CHECKPOINT_SHA256 = "4af605ec649b3c4d44bfe47d04457e4aecce733c277f4c0600caa65edc54b9f8"
CUTOFF = pd.Timestamp("2017-07-30")
START = pd.Timestamp("2017-07-31")
END = pd.Timestamp("2017-08-15")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Không chấm test lần hai: biên nhận đã tồn tại ở {OUTPUT}")
    checkpoint_path = RUN / "best_gru.pt"
    if sha256(checkpoint_path) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Checkpoint khác bản stride=2 epoch 3 đã được cố định")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["epoch"] != 3 or checkpoint["config"]["stride"] != 2:
        raise ValueError("Sai checkpoint/epoch/stride")
    if checkpoint["architecture"] != "EncoderDecoderGRU":
        raise ValueError("Sai kiến trúc checkpoint")
    train = pd.read_csv(DATA / "train_split.csv", parse_dates=["date"])
    if train.date.max() != pd.Timestamp("2017-07-14"):
        raise ValueError("Lịch sử train không đúng ngày cắt đã huấn luyện")
    reference = json.loads((ROOT / "models/gru_90x16_20261130_174659/metrics.json").read_text())
    for name in ("train_split.csv", "stores.csv", "holidays_events.csv"):
        if sha256(DATA/name) != reference["input_sha256"][name]:
            raise ValueError(f"Dữ liệu đã thay đổi trước lần chấm test: {name}")
    trained_keys = set(zip(train.store_nbr, train.family))
    previous_audit = pd.read_csv(RUN / "untrained_57_series_raw_history.csv")
    cold_keys = set(zip(previous_audit.store_nbr, previous_audit.family))
    if len(trained_keys) != 1725 or len(cold_keys) != 57 or trained_keys & cold_keys:
        raise ValueError("Không khớp hai nhóm chuỗi được cố định trước test")
    if not (previous_audit.total_sales.eq(0).all() and previous_audit.positive_days.eq(0).all()):
        raise ValueError("Nhóm 57 không đáp ứng quy tắc zero đã biết trước test")

    validation_parts, test_parts = [], []
    for chunk in pd.read_csv(DATA / "train.csv", chunksize=200000, parse_dates=["date"]):
        validation = chunk.loc[chunk.date.between("2017-07-15", CUTOFF)]
        test = chunk.loc[chunk.date.between(START, END)]
        if len(validation):
            validation_parts.append(validation)
        if len(test):
            test_parts.append(test)
    validation = pd.concat(validation_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    expected_keys = trained_keys | cold_keys
    for name, frame in (("validation", validation), ("test", test)):
        if len(frame) != 28512 or set(zip(frame.store_nbr, frame.family)) != expected_keys:
            raise ValueError(f"{name}: thiếu dòng hoặc sai tập 1.782 chuỗi")
        if frame.duplicated(["store_nbr", "family", "date"]).any():
            raise ValueError(f"{name}: trùng khóa chuỗi/ngày")
        if not frame.groupby(["store_nbr", "family"]).size().eq(16).all():
            raise ValueError(f"{name}: mỗi chuỗi phải có đủ 16 ngày")
    validation_cold = np.array([k in cold_keys for k in zip(validation.store_nbr, validation.family)])
    if not validation.loc[validation_cold, "sales"].eq(0).all():
        raise ValueError("Nhóm 57 không toàn zero trên lịch sử validation trước test")
    # Persist all original test rows; only deterministic calendar flags are added.
    for day in (1, 2):
        test[f"is_jan{day}"] = ((test.date.dt.month == 1) & (test.date.dt.day == day)).astype(int)
    test_path = DATA / "test_raw_20170731_20170815.csv"
    if test_path.exists():
        existing = pd.read_csv(test_path, parse_dates=["date"])
        pd.testing.assert_frame_equal(existing, test, check_dtype=False)
    else:
        test.to_csv(test_path, index=False)

    future_inputs = test.copy()
    future_inputs["sales"] = np.nan  # no held-out label enters Dataset or scaling
    dataset = SalesForecastDataset(
        pd.concat([train, validation, future_inputs], ignore_index=True),
        DATA / "holidays_events.csv", DATA / "stores.csv", cutoffs=[CUTOFF],
        lookback=90, horizon=16, store_to_id=checkpoint["store_to_id"],
        family_to_id=checkpoint["family_to_id"],
    )
    if len(dataset) != 1782:
        raise ValueError("Dataset không có đúng một mẫu cho mỗi chuỗi")
    torch.set_num_threads(4)
    model = EncoderDecoderGRU(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
    protocol = {
        "status": "frozen_before_inference", "checkpoint_epoch": 3, "training_stride": 2,
        "checkpoint_sha256": sha256(checkpoint_path), "model_args": checkpoint["model_args"],
        "model_source_sha256": sha256(ROOT / "src/model.py"),
        "dataset_source_sha256": sha256(ROOT / "src/dataset.py"),
        "history_source": "train_split.csv through 2017-07-14 + all raw validation rows 2017-07-15..2017-07-30",
        "history_cutoff": str(CUTOFF.date()), "test_start": str(START.date()), "test_end": str(END.date()),
        "test_source": "original train.csv; date selection only, no row/series/sales filtering",
        "test_sha256": sha256(test_path), "train_split_sha256": sha256(DATA / "train_split.csv"),
        "trained_series": 1725, "cold_series": 57, "lookback": 90, "horizon": 16,
        "batch_size": 512, "device": "cpu", "torch_version": torch.__version__,
        "zero_rule": "predict 0 for the predeclared 57 series only; report separately from GRU",
        "no_test_labels_in_model_inputs": True, "no_optimizer_or_training": True,
        "model_prediction_passes": 1, "retuning_after_test": False,
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    save_json(OUTPUT / "protocol_frozen.json", protocol)
    records, cold_history = [], []
    inverse_store = {v: k for k, v in checkpoint["store_to_id"].items()}
    inverse_family = {v: k for k, v in checkpoint["family_to_id"].items()}
    with torch.no_grad():
        for batch in loader:
            if batch["target_mask"].any():
                raise ValueError("Nhãn test lọt vào Dataset")
            if not (batch["past_days"] <= batch["cutoff_day"][:, None]).all():
                raise ValueError("Lịch sử vượt ngày cắt")
            gru = log_predictions(predict_batch(model, batch), batch).clamp_min(0)
            naive = seasonal_naive(batch)
            if not torch.isfinite(gru).all() or not torch.isfinite(naive).all():
                raise FloatingPointError("Dự báo không hữu hạn; không được chạy lại để điều chỉnh")
            for i in range(len(batch["store_id"])):
                store = inverse_store[batch["store_id"][i].item()]
                family = inverse_family[batch["family_id"][i].item()]
                if (store, family) in cold_keys:
                    cold_history.append({
                        "store_nbr": int(store), "family": family,
                        "observed_past_days": int(batch["past_mask"][i].sum()),
                        "mean": batch["mean"][i].item(), "scale": batch["scale"][i].item(),
                    })
                for j in range(16):
                    records.append({"store_nbr": store, "family": family,
                                    "date": EPOCH + pd.Timedelta(days=batch["future_days"][i, j].item()),
                                    "gru_log_sales": gru[i, j, 0].item(),
                                    "naive_log_sales": naive[i, j, 0].item()})
    # Save predictions before scoring, so verification never needs another forward.
    forecasts = pd.DataFrame(records)
    forecasts.to_csv(OUTPUT / "forecasts_before_scoring.csv", index=False)
    predictions = test.merge(forecasts, on=["store_nbr", "family", "date"],
                              how="left", validate="one_to_one")
    if len(predictions) != 28512 or predictions[["gru_log_sales", "naive_log_sales"]].isna().any().any():
        raise ValueError("Thiếu dòng dự báo")
    predictions["series_seen_in_training"] = [k in trained_keys for k in zip(predictions.store_nbr, predictions.family)]
    predictions["prediction"] = np.expm1(predictions.gru_log_sales)
    predictions["baseline_prediction"] = np.expm1(predictions.naive_log_sales)
    predictions["zero_rule_prediction"] = np.where(predictions.series_seen_in_training, np.nan, 0.)
    actual_log = np.log1p(predictions.sales)
    cohorts = {}
    for name, mask in (("all", pd.Series(True, index=predictions.index)),
                       ("trained_series", predictions.series_seen_in_training),
                       ("untrained_57_series", ~predictions.series_seen_in_training)):
        part = predictions.loc[mask]
        cohorts[name] = {
            "series": int(part[["store_nbr", "family"]].drop_duplicates().shape[0]), "rows": len(part),
            "zero_target_rows": int(part.sales.eq(0).sum()),
            "gru_rmsle": float(np.sqrt(((actual_log[mask]-part.gru_log_sales)**2).mean())),
            "seasonal_naive_rmsle": float(np.sqrt(((actual_log[mask]-part.naive_log_sales)**2).mean())),
            "zero_rule_rmsle": float(np.sqrt((actual_log[mask]**2).mean())) if name == "untrained_57_series" else None,
            "gru_positive_prediction_rows": int(part.prediction.gt(0).sum()),
            "gru_zero_prediction_rows": int(part.prediction.eq(0).sum()),
            "gru_prediction_max": float(part.prediction.max()),
        }
    assert [(x["series"], x["rows"]) for x in cohorts.values()] == [(1782,28512),(1725,27600),(57,912)]
    if sha256(checkpoint_path) != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Checkpoint đã bị thay đổi trong quá trình chấm")
    predictions.to_csv(OUTPUT / "predictions.csv", index=False)
    save_json(OUTPUT / "metrics.json", {
        "status": "completed_single_frozen_evaluation", "protocol": protocol,
        "cohorts": cohorts, "cold_series_history": cold_history,
        "gru_policy": "same model for all 1782 series; log predictions clipped at 0 uniformly; no cold-series override",
        "baseline_policy": "repeat last 7 observed calendar days (raw validation 2017-07-24..30); past-mean fallback only for missing lags",
        "zero_rule_applied_to_gru": False, "retuning_after_test": False,
    })
    print(json.dumps(cohorts, ensure_ascii=False, indent=2))
    print(f"Completed exactly one prediction pass. Results: {OUTPUT}")


if __name__ == "__main__":
    main()

"""Shared historical replay/submission pipeline with a mandatory RMSLE gate.

Windowing, masks, normalization and known covariates are delegated unchanged
to SalesForecastDataset. Both replay and submission call predict_forecast.
Replay reproduces the historical pure-GRU experiment; submission alone routes
the 57 absent series to the zero rule. No fitting or optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import EPOCH, FUTURE_FEATURE_NAMES, SalesForecastDataset
from src.metrics import rmsle
from src.model import EncoderDecoderGRU, predict_batch
from src.train import log_predictions


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
REFERENCE_DIR = ROOT / "models/gru_90x16_stride2_plateau_20261130"
REPLAY_CUTOFF = pd.Timestamp("2017-07-30")
SUBMISSION_CUTOFF = pd.Timestamp("2017-08-15")
EXPECTED_RMSLE = .4381
TOLERANCE = 1e-4


class PipelineError(RuntimeError):
    pass


def resolve_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        candidates = [path/name for name in ("gru_final.pt", "best_gru.pt") if (path/name).is_file()]
        if len(candidates) != 1:
            raise PipelineError(f"Cần đúng một checkpoint gru_final.pt/best_gru.pt trong {path}")
        return candidates[0]
    if not path.is_file():
        raise PipelineError(f"Chưa có checkpoint: {path}; pipeline không tự huấn luyện")
    return path


def read_raw_period(first, last):
    """CSV selection only; windowing/normalization/features remain in Dataset."""
    parts = []
    for chunk in pd.read_csv(RAW/"train.csv", parse_dates=["date"], chunksize=200000):
        part = chunk.loc[chunk.date.between(first, last)]
        if len(part):
            parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_history(cutoff):
    if cutoff == REPLAY_CUTOFF:
        # Reproduce the actual historical protocol, including the 16 observed
        # zero days for cold series. This is input loading, not a second
        # implementation of windows or feature construction.
        path = DATA/"train_split.csv"
        base = pd.read_csv(path, parse_dates=["date"])
        if base.date.max() != pd.Timestamp("2017-07-14"):
            raise PipelineError("Ngày cuối train_split khác thí nghiệm tham chiếu")
        receipt = REFERENCE_DIR/"test_raw_28512_once/protocol_frozen.json"
        if receipt.exists():
            frozen = json.loads(receipt.read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest() != frozen["train_split_sha256"]:
                raise PipelineError("train_split khác bản dùng để đo mốc 0,4381")
        observed = read_raw_period(base.date.max()+pd.Timedelta(days=1), cutoff)
        frame = pd.concat([base, observed], ignore_index=True)
        metadata = {"history_file": "train_split.csv + raw observed validation 2017-07-15..30",
                    "base_history_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "full_file_rows": len(frame), "mode": "historical_pure_gru_replay"}
    else:
        path = DATA/"train_filtered.csv"
        frame = pd.read_csv(path, parse_dates=["date"])
        metadata = {"history_file": str(path), "full_file_rows": len(frame),
                    "full_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "mode": "submission_with_zero_rule"}
    if frame.empty or frame.date.isna().any():
        raise PipelineError("Lịch sử rỗng hoặc có ngày không hợp lệ")
    history = frame.loc[frame.date <= cutoff].copy()
    if history.empty or history.date.max() != cutoff:
        raise PipelineError(f"Lịch sử không kết thúc tại cutoff {cutoff.date()}")
    return history, metadata


def load_future(cutoff):
    first, last = cutoff+pd.Timedelta(days=1), cutoff+pd.Timedelta(days=16)
    if cutoff == SUBMISSION_CUTOFF:
        frame = pd.read_csv(RAW / "test.csv", parse_dates=["date"])
    elif cutoff == REPLAY_CUTOFF:
        frame = read_raw_period(first, last)
    else:
        raise PipelineError("Chỉ hỗ trợ cutoff 2017-07-30 (replay) hoặc 2017-08-15 (nộp bài)")
    if frame.empty or len(frame) != 28512 or frame.date.min() != first or frame.date.max() != last:
        raise PipelineError("Cần đúng 28.512 dòng cho đủ 16 ngày tương lai")
    if frame.id.duplicated().any() or frame.duplicated(["store_nbr", "family", "date"]).any():
        raise PipelineError("Trùng ID hoặc khóa chuỗi/ngày tương lai")
    if not frame.groupby(["store_nbr", "family"]).size().eq(16).all():
        raise PipelineError("Mỗi chuỗi tương lai phải có đủ 16 ngày")
    return frame


def zero_series_policy(history, future):
    """Routing only, never feature engineering. No labels from future are read."""
    future_keys = set(zip(future.store_nbr, future.family))
    history_keys = set(zip(history.store_nbr, history.family))
    missing = future_keys-history_keys
    problems = []
    if len(missing) == 57:
        zero_keys = missing
    else:
        # The audited list was established from history before held-out test.
        # It diagnoses an inconsistent submission-history file without ever
        # running these 57 pairs through the submission model.
        audit_path = REFERENCE_DIR / "untrained_57_series_raw_history.csv"
        if not audit_path.exists():
            raise PipelineError(f"Thiếu danh sách 57 chuỗi và lịch sử có {len(missing)} chuỗi vắng mặt")
        audit = pd.read_csv(audit_path)
        if not audit.total_sales.eq(0).all() or not audit.positive_days.eq(0).all():
            raise PipelineError("Danh sách zero không đáp ứng quy tắc lịch sử")
        zero_keys = set(zip(audit.store_nbr, audit.family))
        problems.append(f"train_filtered.csv có {len(history_keys)} chuỗi, {len(missing)} chuỗi vắng mặt; yêu cầu là 1.725 chuỗi và 57 chuỗi vắng mặt")
    if len(zero_keys) != 57 or not zero_keys <= future_keys:
        raise PipelineError("Danh sách zero không khớp 57 chuỗi tương lai")
    historical_zero_rows = np.array([k in zero_keys for k in zip(history.store_nbr, history.family)])
    if history.loc[historical_zero_rows, "sales"].gt(0).any():
        raise PipelineError("Chuỗi thuộc luật zero có doanh số dương trong lịch sử")
    return zero_keys, problems


@torch.no_grad()
def predict_forecast(checkpoint, history, future, cutoff, zero_keys):
    """Single shared implementation for replay AND submission; no labels used.

    Return rows in future-input order. Zero-series rows never enter the Dataset
    or model. History is independently truncated here to enforce the cutoff.
    """
    cutoff = pd.Timestamp(cutoff)
    checkpoint_path = resolve_checkpoint(checkpoint)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if saved.get("training_status", "completed") != "completed":
        raise PipelineError("Checkpoint chưa hoàn tất huấn luyện; không được dùng để ghi file nộp")
    if "training_cutoff" in saved and pd.Timestamp(saved["training_cutoff"]) > cutoff:
        raise PipelineError("Checkpoint đã huấn luyện sau cutoff; không được dùng cho replay quá khứ")
    if saved["architecture"] != "EncoderDecoderGRU" or saved["lookback"] != 90 or saved["horizon"] != 16:
        raise PipelineError("Checkpoint phải là encoder-decoder GRU 90 -> 16")
    if list(saved["future_feature_names"]) != list(FUTURE_FEATURE_NAMES):
        raise PipelineError("Thứ tự biến tương lai khác checkpoint")
    history = history.loc[history.date <= cutoff].copy()
    future_keys = set(zip(future.store_nbr, future.family))
    model_keys = future_keys-set(zero_keys)
    if not set(zero_keys) <= future_keys:
        raise PipelineError("Zero keys không nằm trong tương lai")
    observed_keys = set(zip(history.store_nbr, history.family))
    if not model_keys <= observed_keys:
        raise PipelineError("Có chuỗi cần dự báo nhưng không có lịch sử và không thuộc luật zero")
    future_model = future.loc[[k in model_keys for k in zip(future.store_nbr, future.family)],
                              ["date", "store_nbr", "family", "onpromotion"]].copy()
    future_model["sales"] = np.nan
    history_model = history.loc[[k in model_keys for k in zip(history.store_nbr, history.family)]]
    dataset = SalesForecastDataset(
        pd.concat([history_model, future_model], ignore_index=True),
        RAW / "holidays_events.csv", RAW / "stores.csv", cutoffs=[cutoff],
        lookback=saved["lookback"], horizon=saved["horizon"],
        store_to_id=saved["store_to_id"], family_to_id=saved["family_to_id"],
    )
    if set(dataset.series_keys) != model_keys:
        raise PipelineError("Dataset có chuỗi ngoài nhóm mô hình")
    torch.set_num_threads(4)
    model = EncoderDecoderGRU(**saved["model_args"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    inverse_store = {v: k for k, v in saved["store_to_id"].items()}
    inverse_family = {v: k for k, v in saved["family_to_id"].items()}
    records = []
    for batch in DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0):
        if batch["target_mask"].any() or not (batch["past_days"] <= batch["cutoff_day"][:, None]).all():
            raise PipelineError("Nhãn tương lai hoặc ngày sau cutoff lọt vào Dataset")
        log_sales = log_predictions(predict_batch(model, batch), batch).cpu().numpy().astype(np.float64)
        sales = np.expm1(log_sales).clip(min=0)
        if not np.isfinite(sales).all():
            raise PipelineError("Dự báo không hữu hạn")
        for i in range(len(batch["store_id"])):
            store = inverse_store[batch["store_id"][i].item()]
            family = inverse_family[batch["family_id"][i].item()]
            for j in range(16):
                records.append({"store_nbr": store, "family": family,
                                "date": EPOCH+pd.Timedelta(days=batch["future_days"][i,j].item()),
                                "sales": sales[i,j,0]})
    result = future[["id", "date", "store_nbr", "family"]].copy()
    modeled = pd.DataFrame(records)
    result = result.merge(modeled, on=["store_nbr", "family", "date"], how="left", validate="one_to_one")
    zero_mask = np.array([k in zero_keys for k in zip(result.store_nbr, result.family)])
    result.loc[zero_mask, "sales"] = 0.
    if len(result) != len(future) or result.sales.isna().any() or not np.isfinite(result.sales).all():
        raise PipelineError("Thiếu hoặc sai dòng dự báo")
    summary = {"model_series": len(model_keys), "zero_series": len(zero_keys),
               "forecast_start": str(result.date.min().date()),
               "forecast_end": str(result.date.max().date()), "rows": len(result)}
    print(f"Chuỗi dự báo bằng mô hình: {summary['model_series']}; gán 0: {summary['zero_series']}; "
          f"từ {summary['forecast_start']} đến {summary['forecast_end']}", flush=True)
    return result, summary


def run_self_check(checkpoint=None):
    history, metadata = load_history(REPLAY_CUTOFF)
    future = load_future(REPLAY_CUTOFF)
    # 0.4381 was measured with pure GRU for all 1,782 series. The submission
    # routing rule is NOT part of that reference experiment. Both modes still
    # use the exact same predictor/forward path and Dataset implementation.
    zero_keys, policy_problems = set(), []
    prediction, summary = predict_forecast(checkpoint or REFERENCE_DIR, history, future,
                                            REPLAY_CUTOFF, zero_keys)
    actual = future[["id", "sales"]].merge(prediction[["id", "sales"]],
                                             on="id", suffixes=("_actual", "_predicted"), validate="one_to_one")
    score = rmsle(actual.sales_actual, actual.sales_predicted)
    difference = abs(score-EXPECTED_RMSLE)
    report = {"rmsle": score, "expected_rmsle": EXPECTED_RMSLE, "absolute_difference": difference,
              "tolerance": TOLERANCE, "passed": difference <= TOLERANCE and not policy_problems,
              "policy_problems": policy_problems, **metadata, **summary,
              "same_predict_function_as_submission": True, "zero_rule_enabled": False,
              "reference_policy": "pure GRU on all 1782 series, same as original test experiment",
              "final_checkpoint_directory_exists": (ROOT/"models/final").is_dir()}
    failure_reasons = list(policy_problems)
    if difference > TOLERANCE:
        failure_reasons.append(f"Sai lệch RMSLE {difference:.8f} vượt ngưỡng {TOLERANCE:g}")
    # Explain the changed zero policy from saved evidence; never use saved
    # predictions or metrics as a substitute for the actual replay above.
    prior_path = REFERENCE_DIR / "test_raw_28512_once/metrics.json"
    if prior_path.exists():
        previous = json.loads(prior_path.read_text())["cohorts"]
        report["reference_pure_gru_rmsle"] = previous["all"]["gru_rmsle"]
        report["reference_rmsle_with_57_zero_rule"] = float(np.sqrt(
            previous["trained_series"]["rows"]*previous["trained_series"]["gru_rmsle"]**2
            /previous["all"]["rows"]))
        report["reference_history"] = "train_split through 2017-07-14 + raw validation 2017-07-15..30"
        zero_reference = report["reference_rmsle_with_57_zero_rule"]
        report["zero_rule_reference_difference_from_target"] = abs(zero_reference-EXPECTED_RMSLE)
    report["failure_reasons"] = failure_reasons if not report["passed"] else []
    (REFERENCE_DIR / "predict_pipeline_self_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(f"Self-check RMSLE={score:.8f}; kỳ vọng={EXPECTED_RMSLE:.4f}; sai lệch={difference:.8f}", flush=True)
    if not report["passed"]:
        raise PipelineError("Self-check không đạt; không ghi file nộp. " + " ".join(failure_reasons))
    return report


def align_submission(predictions, template):
    if predictions.id.duplicated().any() or template.id.duplicated().any():
        raise PipelineError("ID dự báo hoặc mẫu nộp bị trùng")
    if len(template) != len(predictions) or set(template.id) != set(predictions.id):
        raise PipelineError("ID không khớp sample_submission.csv")
    submission = template[["id"]].merge(predictions[["id", "sales"]], on="id", how="left", sort=False,
                                         validate="one_to_one")
    if not np.array_equal(submission.id, template.id) or not np.isfinite(submission.sales).all() or submission.sales.lt(0).any():
        raise PipelineError("Thứ tự ID hoặc sales không hợp lệ")
    return submission


def run(args):
    cutoff = pd.Timestamp(args.cutoff)
    if cutoff == REPLAY_CUTOFF:
        return run_self_check(args.checkpoint)
    if cutoff != SUBMISSION_CUTOFF:
        raise PipelineError("Cutoff nộp bài phải là 2017-08-15")
    run_self_check()  # Always before writing, even with an explicit checkpoint.
    checkpoint = resolve_checkpoint(args.checkpoint)
    history, _ = load_history(cutoff)
    future = load_future(cutoff)
    zero_keys, problems = zero_series_policy(history, future)
    if problems:
        raise PipelineError(" ".join(problems))
    predictions, summary = predict_forecast(checkpoint, history, future, cutoff, zero_keys)
    if summary["model_series"] != 1725 or summary["zero_series"] != 57:
        raise PipelineError("Cần 1.725 chuỗi mô hình và 57 chuỗi gán zero")
    submission = align_submission(predictions, pd.read_csv(RAW/"sample_submission.csv"))
    output = Path(args.output)
    if output.exists():
        raise PipelineError(f"File đầu ra đã tồn tại: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix+".tmp")
    submission.to_csv(temporary, index=False)
    temporary.replace(output)
    print(f"Đã ghi {len(submission):,} dòng vào {output}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"models/final")
    parser.add_argument("--cutoff", default="2017-08-15")
    parser.add_argument("--output", type=Path, default=ROOT/"submission.csv")
    args = parser.parse_args()
    try:
        run(args)
    except (PipelineError, FileNotFoundError, ValueError) as error:
        parser.exit(2, f"DỪNG: {error}\n")

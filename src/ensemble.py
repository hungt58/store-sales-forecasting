"""Raw-log ensemble inference using the existing Dataset and GRU only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import EPOCH, SalesForecastDataset
from src.model import EncoderDecoderGRU, predict_batch
from src.train import log_predictions


def mean_log_forecasts(log_forecasts):
    values = np.asarray(log_forecasts, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or not np.isfinite(values).all():
        raise ValueError("Cần ma trận dự báo log hữu hạn [models, rows]")
    # Do NOT clip individual model logs before averaging.
    return values.mean(axis=0)


def sales_from_logs(log_sales):
    result = np.expm1(np.asarray(log_sales, dtype=np.float64)).clip(min=0)
    if not np.isfinite(result).all():
        raise FloatingPointError("Dự báo sales không hữu hạn")
    return result


def make_forecast_dataset(history, future, checkpoint, cutoff, zero_keys, data_dir):
    model_keys = set(zip(future.store_nbr, future.family))-set(zero_keys)
    history = history.loc[history.date <= cutoff]
    if not model_keys <= set(zip(history.store_nbr, history.family)):
        raise ValueError("Chuỗi mô hình thiếu lịch sử")
    past = history.loc[[key in model_keys for key in zip(history.store_nbr, history.family)]]
    known = future.loc[[key in model_keys for key in zip(future.store_nbr, future.family)],
                       ["date", "store_nbr", "family", "onpromotion"]].copy()
    known["sales"] = np.nan
    return SalesForecastDataset(
        pd.concat([past, known], ignore_index=True), data_dir/"holidays_events.csv",
        data_dir/"stores.csv", cutoffs=[cutoff], lookback=90, horizon=16,
        store_to_id=checkpoint["store_to_id"], family_to_id=checkpoint["family_to_id"],
    )


@torch.no_grad()
def forecast_raw_logs(checkpoint, dataset, future, zero_keys):
    """One forward per model; holdout sales never enter the Dataset."""
    model = EncoderDecoderGRU(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    stores = {v: k for k, v in checkpoint["store_to_id"].items()}
    families = {v: k for k, v in checkpoint["family_to_id"].items()}
    records = []
    for batch in DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0):
        if batch["target_mask"].any() or not (batch["past_days"] <= batch["cutoff_day"][:, None]).all():
            raise ValueError("Nhãn hoặc ngày tương lai lọt vào đầu vào")
        logs = log_predictions(predict_batch(model, batch), batch).numpy().astype(np.float64)
        if not np.isfinite(logs).all():
            raise FloatingPointError("Log dự báo không hữu hạn")
        for i in range(len(batch["store_id"])):
            store, family = stores[batch["store_id"][i].item()], families[batch["family_id"][i].item()]
            if (store, family) in zero_keys:
                raise ValueError("Chuỗi zero không được vào mô hình")
            for j in range(16):
                records.append({"store_nbr": store, "family": family,
                                "date": EPOCH+pd.Timedelta(days=batch["future_days"][i,j].item()),
                                "raw_log_prediction": logs[i,j,0]})
    result = future[["id", "date", "store_nbr", "family"]].merge(
        pd.DataFrame(records), on=["store_nbr", "family", "date"], how="left", validate="one_to_one")
    zero = np.array([key in zero_keys for key in zip(result.store_nbr, result.family)])
    result.loc[zero, "raw_log_prediction"] = 0.
    if not np.array_equal(result.id, future.id) or not np.isfinite(result.raw_log_prediction).all():
        raise ValueError("Thiếu hoặc lệch ID khi ghép dự báo")
    return result

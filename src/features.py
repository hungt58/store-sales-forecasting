"""Daily panels for GRU: keep removed dates missing instead of joining gaps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "scaled_log_sales", "sales_available", "scaled_log_onpromotion",
    "promotion_available", "weekday_sin", "weekday_cos", "year_sin",
    "year_cos", "is_jan1", "is_jan2",
]


@dataclass
class SalesPanel:
    features: np.ndarray  # series, calendar day, features
    log_sales: np.ndarray
    observed: np.ndarray
    dates: pd.DatetimeIndex
    keys: list
    store_indices: np.ndarray
    family_indices: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    promo_mean: float
    promo_scale: float
    train_end: int
    validation_end: int

    def positions(self, frame):
        key_to_index = {key: i for i, key in enumerate(self.keys)}
        series = np.array([key_to_index[key] for key in
                           zip(frame.store_nbr, frame.family)], dtype=np.int64)
        days = self.dates.get_indexer(frame.date)
        if (days < 0).any():
            raise ValueError("Ngày nằm ngoài lịch của panel")
        return series, days


def build_panel(train, validate, test):
    """Fit sales/promotion scales exclusively on train, retain all target rows."""
    frames = (train, validate, test)
    for frame in frames:
        if frame.duplicated(["store_nbr", "family", "date"]).any():
            raise ValueError("Trùng khóa cửa hàng–nhóm hàng–ngày")
        numeric = frame[["sales", "onpromotion"]].to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or (numeric < 0).any():
            raise ValueError("sales/onpromotion phải hữu hạn và không âm")
        for column, day in (("is_jan1", 1), ("is_jan2", 2)):
            expected = ((frame.date.dt.month == 1) & (frame.date.dt.day == day))
            if not np.array_equal(frame[column].to_numpy(), expected.astype(int)):
                raise ValueError(f"{column} không khớp date")
    keys = sorted(set(zip(train.store_nbr, train.family)))
    known = set(keys)
    for frame in (validate, test):
        if not set(zip(frame.store_nbr, frame.family)) <= known:
            raise ValueError("Validation/test có chuỗi chưa xuất hiện trong train")
    dates = pd.date_range(train.date.min(), test.date.max(), freq="D")
    shape = (len(keys), len(dates))
    log_sales = np.full(shape, np.nan, dtype=np.float32)
    promos = np.zeros(shape, dtype=np.float32)
    observed = np.zeros(shape, dtype=bool)
    key_map = {key: i for i, key in enumerate(keys)}
    for frame in frames:
        s = np.array([key_map[k] for k in zip(frame.store_nbr, frame.family)])
        d = dates.get_indexer(frame.date)
        log_sales[s, d] = np.log1p(frame.sales.to_numpy(dtype=np.float32))
        promos[s, d] = np.log1p(frame.onpromotion.to_numpy(dtype=np.float32))
        observed[s, d] = True
    train_end = dates.get_loc(train.date.max()) + 1
    validation_end = dates.get_loc(validate.date.max()) + 1
    mean = np.nanmean(log_sales[:, :train_end], axis=1, keepdims=True)
    scale = np.maximum(np.nanstd(log_sales[:, :train_end], axis=1, keepdims=True), 1.0)
    train_promos = promos[:, :train_end][observed[:, :train_end]]
    promo_mean = float(train_promos.mean())
    promo_scale = max(float(train_promos.std()), 1.0)
    features = np.zeros((*shape, len(FEATURE_NAMES)), dtype=np.float32)
    features[:, :, 0] = np.where(observed, (log_sales - mean) / scale, 0)
    features[:, :, 1] = observed
    features[:, :, 2] = np.where(observed, (promos - promo_mean) / promo_scale, 0)
    features[:, :, 3] = observed
    for index, values in enumerate((
        np.sin(2 * np.pi * dates.dayofweek / 7),
        np.cos(2 * np.pi * dates.dayofweek / 7),
        np.sin(2 * np.pi * (dates.dayofyear - 1) / 365.25),
        np.cos(2 * np.pi * (dates.dayofyear - 1) / 365.25),
        ((dates.month == 1) & (dates.day == 1)).astype(int),
        ((dates.month == 1) & (dates.day == 2)).astype(int),
    ), start=4):
        features[:, :, index] = np.asarray(values, dtype=np.float32)
    stores = {x: i for i, x in enumerate(sorted({k[0] for k in keys}))}
    families = {x: i for i, x in enumerate(sorted({k[1] for k in keys}))}
    return SalesPanel(features, log_sales, observed, dates, keys,
                      np.array([stores[k[0]] for k in keys]),
                      np.array([families[k[1]] for k in keys]),
                      mean, scale, promo_mean, promo_scale, train_end, validation_end)

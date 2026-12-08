"""Masked 90-day histories and 16-day targets for direct GRU forecasting.

``cutoff`` is the LAST observed day (inclusive). History is [cutoff-89,
cutoff]; targets/known covariates are [cutoff+1, cutoff+16]. Missing dates
and padding are zero placeholders with False masks, never observed zeros.
Future sales are returned ONLY as targets. No forward/backward filling occurs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import DATA_DIR, load_splits


FUTURE_FEATURE_NAMES = (
    "log_onpromotion", "day_of_week", "day_of_month", "is_payday_15",
    "is_payday_month_end", "is_holiday", "is_holiday_national",
    "is_holiday_regional", "is_holiday_local", "is_work_day", "is_jan1",
)
HOLIDAY_FEATURE_NAMES = FUTURE_FEATURE_NAMES[5:10]
EPOCH = pd.Timestamp("1970-01-01")


def category_ids(frame):
    """Fit deterministic contiguous embedding IDs; fit on train and reuse."""
    return (
        {value: i for i, value in enumerate(sorted(frame.store_nbr.unique()))},
        {value: i for i, value in enumerate(sorted(frame.family.unique()))},
    )


def _read_frame(value):
    return pd.read_csv(value) if isinstance(value, (str, Path)) else value.copy()


def _daily_dates(values):
    dates = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize()):
        raise ValueError("Ngày phải hợp lệ, không có múi giờ và không chứa giờ trong ngày")
    return dates


def _holiday_flags(holidays, stores, store_numbers, dates):
    """Calendar-only flags; transferred originals and nonholiday Events excluded."""
    events = _read_frame(holidays)
    metadata = _read_frame(stores)
    if not {"date", "type", "locale", "locale_name", "transferred"} <= set(events):
        raise ValueError("holidays_events thiếu cột bắt buộc")
    if not {"store_nbr", "city", "state"} <= set(metadata):
        raise ValueError("stores thiếu store_nbr, city hoặc state")
    if metadata.store_nbr.duplicated().any():
        raise ValueError("stores có store_nbr trùng")
    metadata = metadata.set_index("store_nbr")
    if not set(store_numbers) <= set(metadata.index):
        raise ValueError("Thiếu thông tin địa phương của cửa hàng")
    local = metadata.loc[store_numbers]
    if local[["city", "state"]].isna().any().any():
        raise ValueError("city/state bị thiếu")
    flags = np.zeros((len(store_numbers), len(dates), len(HOLIDAY_FEATURE_NAMES)), dtype=np.float32)
    events["date"] = _daily_dates(events["date"])
    transferred = events.transferred.astype(str).str.lower()
    if not transferred.isin(["true", "false"]).all():
        raise ValueError("transferred phải là True hoặc False")
    events = events.loc[transferred.eq("false")]
    for row in events.itertuples(index=False):
        if row.type == "Event":
            continue
        if row.type not in {"Holiday", "Transfer", "Additional", "Bridge", "Work Day"}:
            raise ValueError(f"Loại ngày lễ không hỗ trợ: {row.type}")
        day = dates.get_indexer([row.date])[0]
        if day < 0:
            continue
        if row.locale == "National":
            applies = np.ones(len(store_numbers), dtype=bool)
            scope_index = 1
        elif row.locale == "Regional":
            applies = local.state.eq(row.locale_name).to_numpy()
            scope_index = 2
        elif row.locale == "Local":
            applies = local.city.eq(row.locale_name).to_numpy()
            scope_index = 3
        else:
            raise ValueError(f"Phạm vi ngày lễ không hỗ trợ: {row.locale}")
        if row.type == "Work Day":
            flags[applies, day, 4] = 1
        else:
            flags[applies, day, 0] = 1
            flags[applies, day, scope_index] = 1
    return flags


class SalesForecastDataset(Dataset):
    """One sample = one (store, family, cutoff), with no precomputed sales scaler.

    With cutoffs=None, each series gets daily training cutoffs from its first
    source row through its last source date minus horizon (controlled by stride).
    Pass explicit cutoffs for fixed-origin validation/test or unlabeled inference.
    All series receive explicit cutoffs, including ones with no past observations.

    Sales and onpromotion may be missing; negative/infinite values are rejected.
    ``sales`` can be omitted for unlabeled inference. Any missing target is masked.
    Future promotion/calendar are assumed known at the forecast origin. Holiday
    inputs must therefore be the calendar available at that origin.

    Output float tensors: past_sales [L,1], target/target_log_sales [H,1],
    future_known [H,11], mean/scale [1]. Bool masks have matching shapes.
    ``target`` is normalized with the SAME past-only mean/scale as past_sales.
    Inverse transform: log_sales = target * scale + mean; sales = expm1(log_sales).
    Missing normalized values stay zero and must be excluded using their masks.
    day_of_week is 0..6 (Monday=0); day_of_month is 1..31, without scaling.
    ID tensors are long scalars. Audit date tensors contain days since 1970-01-01.
    """

    future_feature_names = FUTURE_FEATURE_NAMES

    def __init__(self, data, holidays_events, stores, *, cutoffs=None,
                 lookback=90, horizon=16, stride=1, store_to_id=None, family_to_id=None):
        if any(not isinstance(x, int) or isinstance(x, bool) or x <= 0
               for x in (lookback, horizon, stride)):
            raise ValueError("lookback, horizon và stride phải là số nguyên dương")
        frame = _read_frame(data)
        if frame.empty or not {"date", "store_nbr", "family", "onpromotion"} <= set(frame):
            raise ValueError("Dữ liệu rỗng hoặc thiếu date/store_nbr/family/onpromotion")
        frame["date"] = _daily_dates(frame.date)
        if frame[["store_nbr", "family"]].isna().any().any():
            raise ValueError("Thiếu store_nbr/family")
        if frame.duplicated(["store_nbr", "family", "date"]).any():
            raise ValueError("Trùng khóa store_nbr/family/date")
        if "sales" not in frame:
            frame["sales"] = np.nan
        for column in ("sales", "onpromotion"):
            frame[column] = pd.to_numeric(frame[column], errors="raise")
            values = frame[column].to_numpy(dtype=np.float64)
            if np.isinf(values).any() or (values < 0).any():
                raise ValueError(f"{column} phải không âm, hữu hạn hoặc bị thiếu")

        explicit = None
        if cutoffs is not None:
            if isinstance(cutoffs, (str, pd.Timestamp, np.datetime64)):
                cutoffs = [cutoffs]
            explicit = _daily_dates(cutoffs).unique().sort_values()
            if len(explicit) == 0:
                raise ValueError("cutoffs không được rỗng")
        left, right = frame.date.min(), frame.date.max()
        if explicit is not None:
            left, right = min(left, explicit.min()), max(right, explicit.max() + pd.Timedelta(days=horizon))
        self.dates = pd.date_range(left - pd.Timedelta(days=lookback-1), right, freq="D")
        self.lookback, self.horizon = lookback, horizon
        self.series_keys = sorted(set(zip(frame.store_nbr, frame.family)))
        fitted_stores, fitted_families = category_ids(frame)
        self.store_to_id = dict(fitted_stores if store_to_id is None else store_to_id)
        self.family_to_id = dict(fitted_families if family_to_id is None else family_to_id)
        for mapping, needed in ((self.store_to_id, fitted_stores), (self.family_to_id, fitted_families)):
            if set(mapping.values()) != set(range(len(mapping))) or len(set(mapping.values())) != len(mapping):
                raise ValueError("Embedding IDs phải duy nhất, liên tục từ 0")
            if not set(needed) <= set(mapping):
                raise ValueError("Có danh mục chưa được fit trên train; hãy cung cấp mapping hợp lệ")

        shape = (len(self.series_keys), len(self.dates))
        self._log_sales = np.zeros(shape, dtype=np.float64)
        self._sales_mask = np.zeros(shape, dtype=bool)
        self._log_promotion = np.zeros(shape, dtype=np.float32)
        self._promotion_mask = np.zeros(shape, dtype=bool)
        key_indices = {key: i for i, key in enumerate(self.series_keys)}
        series = np.array([key_indices[key] for key in zip(frame.store_nbr, frame.family)])
        days = self.dates.get_indexer(frame.date)
        for column, values, mask in (("sales", self._log_sales, self._sales_mask),
                                     ("onpromotion", self._log_promotion, self._promotion_mask)):
            observed = frame[column].notna().to_numpy()
            values[series[observed], days[observed]] = np.log1p(frame.loc[observed, column].to_numpy(dtype=np.float64))
            mask[series[observed], days[observed]] = True

        numbers = sorted(fitted_stores)
        store_positions = {number: i for i, number in enumerate(numbers)}
        self._series_store_positions = np.array([store_positions[k[0]] for k in self.series_keys])
        self._holidays = _holiday_flags(holidays_events, stores, numbers, self.dates)
        self._calendar = np.column_stack((
            self.dates.dayofweek, self.dates.day,
            self.dates.day == 15, self.dates.is_month_end,
            (self.dates.month == 1) & (self.dates.day == 1),
        )).astype(np.float32)
        self._date_days = ((self.dates - EPOCH).days).to_numpy(dtype=np.int64)
        sample_series, sample_days = [], []
        explicit_positions = self.dates.get_indexer(explicit) if explicit is not None else None
        bounds = frame.groupby(["store_nbr", "family"]).date.agg(["min", "max"])
        for s, key in enumerate(self.series_keys):
            if explicit_positions is not None:
                origins = explicit_positions
            else:
                first, last = bounds.loc[key, ["min", "max"]]
                start, end = self.dates.get_loc(first), self.dates.get_loc(last) - horizon
                origins = np.arange(start, end + 1, stride, dtype=np.int64)
            sample_series.append(np.full(len(origins), s, dtype=np.int64))
            sample_days.append(origins)
        self.sample_series = np.concatenate(sample_series)
        self.sample_cutoff_indices = np.concatenate(sample_days)
        if len(self.sample_series) == 0:
            raise ValueError("Không có mẫu; dữ liệu quá ngắn cho horizon, hoặc dùng cutoffs tường minh")

    def __len__(self):
        return len(self.sample_series)

    def __getitem__(self, index):
        s = self.sample_series[index]
        cutoff = self.sample_cutoff_indices[index]
        # The sole history/statistics slice ends at cutoff+1 (Python exclusive).
        past_slice = slice(cutoff - self.lookback + 1, cutoff + 1)
        future_slice = slice(cutoff + 1, cutoff + self.horizon + 1)
        past_mask = self._sales_mask[s, past_slice].copy()
        past_logs = self._log_sales[s, past_slice]
        observed_past = past_logs[past_mask]
        mean = float(observed_past.mean()) if len(observed_past) else 0.0
        std = float(observed_past.std(ddof=0)) if len(observed_past) else 0.0
        scale = std if std > 1e-6 else 1.0
        past = np.zeros(self.lookback, dtype=np.float32)
        past[past_mask] = (observed_past - mean) / scale
        target_mask = self._sales_mask[s, future_slice].copy()
        target_logs = self._log_sales[s, future_slice].copy()
        target = np.zeros(self.horizon, dtype=np.float32)
        target[target_mask] = (target_logs[target_mask] - mean) / scale

        calendar = self._calendar[future_slice]
        holidays = self._holidays[self._series_store_positions[s], future_slice]
        future = np.column_stack((self._log_promotion[s, future_slice],
                                  calendar[:, :4], holidays, calendar[:, 4]))
        future_mask = np.ones_like(future, dtype=bool)
        future_mask[:, 0] = self._promotion_mask[s, future_slice]
        store, family = self.series_keys[s]
        def column(values, dtype=torch.float32):
            return torch.tensor(values, dtype=dtype).unsqueeze(-1)
        return {
            "past_sales": column(past), "past_mask": column(past_mask, torch.bool),
            "future_known": torch.tensor(future, dtype=torch.float32),
            "future_known_mask": torch.tensor(future_mask, dtype=torch.bool),
            "target": column(target), "target_mask": column(target_mask, torch.bool),
            "target_log_sales": column(target_logs),
            "mean": torch.tensor([mean], dtype=torch.float32),
            "scale": torch.tensor([scale], dtype=torch.float32),
            "store_id": torch.tensor(self.store_to_id[store], dtype=torch.long),
            "family_id": torch.tensor(self.family_to_id[family], dtype=torch.long),
            "cutoff_day": torch.tensor(self._date_days[cutoff], dtype=torch.long),
            "past_days": torch.tensor(self._date_days[past_slice], dtype=torch.long),
            "future_days": torch.tensor(self._date_days[future_slice], dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--split", choices=("train", "validate", "test"), default="validate")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train, validate, test = load_splits(args.data_dir)
    store_ids, family_ids = category_ids(train)
    if args.split == "train":
        frame, cutoffs = train, None
    elif args.split == "validate":
        frame, cutoffs = pd.concat([train, validate], ignore_index=True), [train.date.max()]
    else:
        frame = pd.concat([train, validate, test], ignore_index=True)
        cutoffs = [validate.date.max()]
    dataset = SalesForecastDataset(frame, args.data_dir / "holidays_events.csv",
                                   args.data_dir / "stores.csv", cutoffs=cutoffs,
                                   store_to_id=store_ids, family_to_id=family_ids)
    batch = next(iter(DataLoader(dataset, batch_size=args.batch_size, shuffle=False)))
    print(f"Split: {args.split}; samples: {len(dataset):,}")
    print(f"Future features: {dataset.future_feature_names}")
    for name, value in batch.items():
        print(f"{name}: {tuple(value.shape)}, {value.dtype}")
    store_52 = next((i for i, s in enumerate(dataset.sample_series)
                     if dataset.series_keys[s][0] == 52), None)
    if store_52 is not None:
        sample = dataset[store_52]
        print(f"Store 52: {sample['past_mask'].sum().item()}/90 observed history days")


if __name__ == "__main__":
    main()

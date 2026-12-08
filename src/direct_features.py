"""Causal direct multi-horizon features indexed by (series, origin, h).

Origin t is the last observed calendar day. lag_1=y[t], lag_k=y[t+1-k].
Rolling means of log1p(sales) include t and ignore missing observations.
Same-weekday means use the latest FOUR target-weekday dates <=t, including
t if weekdays match. No target-relative shift may cross the origin.
"""

from __future__ import annotations

import numbers
import numpy as np
import pandas as pd

from src.dataset import FUTURE_FEATURE_NAMES, _holiday_flags, category_ids


LAGS = tuple(range(1, 15))+(21, 28)
WINDOWS = (7, 14, 28, 56)
FEATURE_NAMES = ([f"lag_{k}" for k in LAGS] + [f"rolling_mean_{k}" for k in WINDOWS]
                 + ["same_weekday_mean_4"] + list(FUTURE_FEATURE_NAMES)
                 + ["store_nbr", "family", "h"])


def _mean_observed(values, axis):
    valid = np.isfinite(values)
    count = valid.sum(axis=axis)
    total = np.where(valid, values, 0).sum(axis=axis, dtype=np.float64)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


class DirectFeaturePanel:
    def __init__(self, train, known_future, holidays, stores):
        self.cutoff = pd.Timestamp(train.date.max())
        if train.duplicated(["store_nbr", "family", "date"]).any():
            raise ValueError("Trùng chuỗi/ngày trong train")
        if train[["date", "store_nbr", "family", "sales", "onpromotion"]].isna().any().any():
            raise ValueError("Train thiếu dữ liệu bắt buộc")
        numeric = train[["sales", "onpromotion"]].to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or (numeric < 0).any():
            raise ValueError("Train có sales/onpromotion âm hoặc không hữu hạn")
        self.keys = sorted(set(zip(train.store_nbr, train.family)))
        self.key_index = {key: i for i, key in enumerate(self.keys)}
        self.store_to_id, self.family_to_id = category_ids(train)
        self.store_codes = np.array([self.store_to_id[k[0]] for k in self.keys], dtype=np.int32)
        self.family_codes = np.array([self.family_to_id[k[1]] for k in self.keys], dtype=np.int32)
        # Include real calendar gaps and padding, not neighboring source rows.
        self.dates = pd.date_range(train.date.min()-pd.Timedelta(days=56), self.cutoff+pd.Timedelta(days=16))
        self.cutoff_index = self.dates.get_loc(self.cutoff)
        shape = (len(self.keys), len(self.dates))
        self.logs = np.full(shape, np.nan, dtype=np.float32)
        self.promotions = np.full(shape, np.nan, dtype=np.float32)
        s = np.array([self.key_index[k] for k in zip(train.store_nbr, train.family)])
        d = self.dates.get_indexer(train.date)
        self.logs[s, d] = np.log1p(train.sales.to_numpy(dtype=np.float64))
        self.promotions[s, d] = np.log1p(train.onpromotion.to_numpy(dtype=np.float64))
        self.first_observation = np.full(len(self.keys), len(self.dates), dtype=np.int32)
        np.minimum.at(self.first_observation, s, d)
        # Only known covariates are read from the future frame. Its sales column
        # is deliberately neither referenced nor copied into the history panel.
        future = known_future.loc[[k in self.key_index for k in zip(known_future.store_nbr, known_future.family)]]
        if len(future):
            if not future.date.gt(self.cutoff).all() or future.date.max() > self.dates[-1]:
                raise ValueError("Known-future frame phải nằm sau cutoff và trong 16 ngày")
            fs = np.array([self.key_index[k] for k in zip(future.store_nbr, future.family)])
            fd = self.dates.get_indexer(future.date)
            self.promotions[fs, fd] = np.log1p(future.onpromotion.to_numpy(dtype=np.float64))
        numbers = sorted(self.store_to_id)
        store_positions = {number: i for i, number in enumerate(numbers)}
        self.store_positions = np.array([store_positions[k[0]] for k in self.keys])
        self.holidays = _holiday_flags(holidays, stores, numbers, self.dates)
        self.calendar = np.column_stack((self.dates.dayofweek, self.dates.day,
                                        self.dates.day == 15, self.dates.is_month_end,
                                        (self.dates.month == 1) & (self.dates.day == 1))).astype(np.float32)
        self.past_features = np.full((*shape, len(LAGS)+len(WINDOWS)), np.nan, dtype=np.float32)
        for column, lag in enumerate(LAGS):
            shift = lag-1
            if shift == 0:
                self.past_features[:, :, column] = self.logs
            else:
                self.past_features[:, shift:, column] = self.logs[:, :-shift]
        valid = np.isfinite(self.logs)
        sums = np.pad(np.cumsum(np.where(valid, self.logs, 0), axis=1, dtype=np.float64), ((0,0),(1,0)))
        counts = np.pad(np.cumsum(valid, axis=1, dtype=np.int32), ((0,0),(1,0)))
        end = np.arange(1, len(self.dates)+1)
        for column, window in enumerate(WINDOWS, len(LAGS)):
            begin = np.maximum(end-window, 0)
            total = sums[:, end]-sums[:, begin]
            n = counts[:, end]-counts[:, begin]
            self.past_features[:, :, column] = np.divide(total, n, out=np.full(total.shape, np.nan), where=n > 0)

    def features(self, series, origins, horizons):
        series, origins, horizons = [np.asarray(x, dtype=np.int64).reshape(-1) for x in (series, origins, horizons)]
        if not (len(series) == len(origins) == len(horizons)):
            raise ValueError("Kích thước index không khớp")
        if ((horizons < 1) | (horizons > 16)).any() or (origins > self.cutoff_index).any():
            raise ValueError("Horizon hoặc origin vượt ranh giới đã biết")
        if (origins < 56).any():
            raise ValueError("Origin trước ngày đầu nguồn train")
        target = origins+horizons
        age = (-horizons) % 7
        weekly_days = origins[:, None]-age[:, None]-7*np.arange(4)[None, :]
        if (weekly_days > origins[:, None]).any():
            raise AssertionError("Lịch cùng thứ vượt ngày gốc")
        weekly = _mean_observed(self.logs[series[:, None], weekly_days], axis=1)
        calendar = self.calendar[target]
        known = np.column_stack((self.promotions[series, target], calendar[:, :4],
                                 self.holidays[self.store_positions[series], target], calendar[:, 4]))
        result = np.column_stack((self.past_features[series, origins], weekly, known,
                                  self.store_codes[series], self.family_codes[series], horizons))
        return np.ascontiguousarray(result, dtype=np.float64)

    def training_sequence(self):
        return DirectTrainingSequence(self)

    def validation_rows(self, frame):
        modeled = frame.loc[[k in self.key_index for k in zip(frame.store_nbr, frame.family)]].copy()
        s = np.array([self.key_index[k] for k in zip(modeled.store_nbr, modeled.family)])
        h = (modeled.date-self.cutoff).dt.days.to_numpy()
        origins = np.full(len(modeled), self.cutoff_index, dtype=np.int32)
        return modeled, self.features(s, origins, h)


class DirectTrainingSequence:
    """All valid t,h rows; features generated in batches without a giant matrix."""

    def __init__(self, panel):
        self.panel = panel
        s, target = np.nonzero(np.isfinite(panel.logs[:, :panel.cutoff_index+1]))
        groups, origins, horizons, labels = [], [], [], []
        for h in range(1, 17):
            origin = target-h
            valid = origin >= panel.first_observation[s]
            groups.append(s[valid].astype(np.int16))
            origins.append(origin[valid].astype(np.int16))
            horizons.append(np.full(int(valid.sum()), h, dtype=np.uint8))
            labels.append(panel.logs[s[valid], target[valid]])
        self.series = np.concatenate(groups)
        self.origins = np.concatenate(origins)
        self.horizons = np.concatenate(horizons)
        self.labels = np.concatenate(labels).astype(np.float32)
        if len(self.labels) == 0:
            raise ValueError("Không có nhãn direct hợp lệ")
        if (self.origins.astype(np.int64)+self.horizons > panel.cutoff_index).any():
            raise AssertionError("Nhãn huấn luyện vượt 2017-07-14")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        scalar = isinstance(index, numbers.Integral)
        if scalar:
            index = slice(int(index), int(index)+1)
        result = self.panel.features(self.series[index], self.origins[index], self.horizons[index])
        return result[0] if scalar else result

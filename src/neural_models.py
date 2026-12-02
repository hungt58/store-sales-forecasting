"""Các nhánh mô hình mạng nơ-ron trực tiếp (Direct PyTorch Panel Forecasters) chạy trên CPU local.

Triển khai theo kết quả đối chiếu trong `submissions/research_improvements.md`:
1. Sửa lịch promotion bất thường (cả đột biến toàn chuỗi và `isolated_blanks` từng cửa hàng).
2. Ước lượng xác suất mở cửa hàng (`predict_store_open_probability`).
3. Nhánh Hurdle trực tiếp (`predict_neural_hurdle`, hỗ trợ `matched=False/True` theo 8 mức cường độ promo).
4. Nhánh Factor có nút spline xu hướng (`predict_neural_factor`, hỗ trợ `adaptive=False/True`).
5. Nhánh Cross-Store Attention theo ngành hàng (`predict_neural_graph`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class NeuralPanelData:
    dates: np.ndarray
    sales: np.ndarray
    promos: np.ndarray
    stores: np.ndarray
    families: np.ndarray
    cutoff: int
    horizon: int

    @property
    def n_stores(self) -> int:
        return len(self.stores)

    @property
    def n_families(self) -> int:
        return len(self.families)


def _cumulative(values: np.ndarray, stride: int = 1) -> np.ndarray:
    prefix = np.zeros((len(values) + stride, *values.shape[1:]), dtype=np.float32)
    for off in range(stride):
        np.cumsum(values[off::stride], axis=0, dtype=np.float32, out=prefix[off + stride :: stride])
    return prefix


def _unusual_schedule(counts: np.ndarray, day: int) -> bool:
    if day < 56:
        return False
    reference = counts[day - 7 * np.arange(1, 9)]
    typical_size = float(np.median(reference.sum(axis=(1, 2))))
    typical_spread = float(np.median(np.log1p(reference).std(axis=1).mean(axis=1)))
    observed = counts[day]
    return bool(
        typical_size > 0
        and observed.sum() > 1.45 * typical_size
        and np.log1p(observed).std(axis=0).mean() < 0.65 * typical_spread
    )


def _isolated_blanks(raw: np.ndarray, day: int, end: int) -> np.ndarray:
    if day < 1 or day + 1 >= end:
        return np.array([], dtype=int)
    active = raw[day - 1 : day + 2].sum(axis=2) > 0
    if int((~active[1]).sum()) > 4:
        return np.array([], dtype=int)
    return np.flatnonzero(active[0] & (~active[1]) & active[2])


def repair_panel_promo_schedule(panel: NeuralPanelData) -> tuple[NeuralPanelData, list[dict]]:
    """Sửa lịch promo lỗi trong vùng tương lai (`>= cutoff`) bằng median cùng thứ lân cận."""
    end = panel.cutoff + panel.horizon
    counts = panel.promos[:end].reshape(-1, panel.n_stores, panel.n_families)
    adjusted = panel.promos.copy()
    grid = adjusted[:end].reshape(-1, panel.n_stores, panel.n_families)
    records = []

    for day in range(panel.cutoff, end):
        neighbor_days = [day + off for off in (-14, -7, 7, 14) if 0 <= day + off < end]
        if not neighbor_days:
            continue
        if _unusual_schedule(counts, day):
            grid[day] = np.median(counts[neighbor_days], axis=0)
            records.append({"date": str(panel.dates[day]), "whole_day": True, "n_stores": panel.n_stores})
            continue
        blanks = _isolated_blanks(counts, day, end)
        if len(blanks) > 0:
            med = np.median(counts[neighbor_days], axis=0)
            grid[day, blanks] = med[blanks]
            records.append({"date": str(panel.dates[day]), "whole_day": False, "n_stores": int(len(blanks))})

    return replace(panel, promos=adjusted), records


def build_neural_panel(
    raw_train: pd.DataFrame,
    future_df: pd.DataFrame,
    repair_promo: bool = True,
) -> tuple[NeuralPanelData, list[dict]]:
    """Tạo lưới `(n_dates, n_stores * n_families)` cho 1 cutoff huấn luyện + `future_df`."""
    tr = raw_train.copy()
    fu = future_df.copy()
    tr["date"] = pd.to_datetime(tr["date"])
    fu["date"] = pd.to_datetime(fu["date"])

    min_date = tr["date"].min()
    max_train_date = tr["date"].max()
    max_future_date = fu["date"].max()

    dates = pd.date_range(min_date, max_future_date, freq="D").to_numpy(dtype="datetime64[D]")
    cutoff = int((np.datetime64(max_train_date, "D") - dates[0]).astype(int)) + 1
    horizon = len(dates) - cutoff

    stores = np.union1d(tr["store_nbr"].unique(), fu["store_nbr"].unique())
    families = np.union1d(tr["family"].astype(str).unique(), fu["family"].astype(str).unique())
    n_series = len(stores) * len(families)

    sales = np.full((len(dates), n_series), np.nan, dtype=np.float32)
    promos = np.zeros((len(dates), n_series), dtype=np.float32)

    def _fill(frame: pd.DataFrame, fill_sales: bool) -> None:
        days = (frame["date"].to_numpy(dtype="datetime64[D]") - dates[0]).astype(int)
        s_idx = pd.Categorical(frame["store_nbr"], categories=stores).codes.astype(int)
        f_idx = pd.Categorical(frame["family"].astype(str), categories=families).codes.astype(int)
        ser = s_idx * len(families) + f_idx
        promos[days, ser] = frame["onpromotion"].to_numpy(dtype=np.float32)
        if fill_sales and "sales" in frame.columns:
            sales[days, ser] = frame["sales"].to_numpy(dtype=np.float32)

    _fill(tr, fill_sales=True)
    _fill(fu, fill_sales=False)

    panel = NeuralPanelData(
        dates=dates,
        sales=sales,
        promos=promos,
        stores=stores,
        families=families,
        cutoff=cutoff,
        horizon=horizon,
    )
    if repair_promo:
        return repair_panel_promo_schedule(panel)
    return panel, []


def align_panel_predictions(pred_sales_2d: np.ndarray, panel: NeuralPanelData, future_df: pd.DataFrame) -> np.ndarray:
    """Căn chỉnh mảng dự báo `(horizon, n_stores * n_families)` về đúng thứ tự hàng của `future_df`."""
    fu_dates = pd.to_datetime(future_df["date"]).to_numpy(dtype="datetime64[D]")
    days = (fu_dates - panel.dates[panel.cutoff]).astype(int)
    s_idx = pd.Categorical(future_df["store_nbr"], categories=panel.stores).codes.astype(int)
    f_idx = pd.Categorical(future_df["family"].astype(str), categories=panel.families).codes.astype(int)
    ser = s_idx * panel.n_families + f_idx
    return np.clip(pred_sales_2d[days, ser].astype(np.float64), 0.0, None)


def _known_calendar(panel: NeuralPanelData, data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    dates = pd.DatetimeIndex(panel.dates)
    stores = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
    events = pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"])

    flags = np.zeros((len(dates), len(stores), 5), dtype=np.float32)
    for event in events.itertuples():
        day = dates.get_indexer([event.date])[0]
        if day < 0 or event.transferred or event.type == "Event":
            continue
        relevant = np.ones(len(stores), dtype=bool)
        if event.locale == "Local":
            relevant = stores.city.to_numpy() == event.locale_name
        elif event.locale == "Regional":
            relevant = stores.state.to_numpy() == event.locale_name
        feature = 2 if event.type == "Work Day" else (0 if event.locale == "National" else 1)
        flags[day, relevant, feature] = 1.0
    flags[1:, :, 3] = flags[:-1, :, 0]
    flags[:-1, :, 4] = flags[1:, :, 0]

    day = dates.day.to_numpy()
    length = dates.days_in_month.to_numpy()
    theta = 2.0 * np.pi * (dates.dayofyear.to_numpy() - 1) / 365.25
    pay_distance = np.minimum.reduce([np.abs(day - 15), day, length - day])
    cols = [
        day / 31.0,
        np.sin(theta),
        np.cos(theta),
        np.sin(2.0 * theta),
        np.cos(2.0 * theta),
        np.sin(2.0 * np.pi * day / 15.25),
        np.cos(2.0 * np.pi * day / 15.25),
        (day == 15) | (day == length),
        pay_distance / 8.0,
        day <= 4,
        day >= length - 3,
        (dates.month == 12) & (day >= 19),
        (dates.month == 1) & (day < 4),
    ]
    return np.stack(cols, axis=1).astype(np.float32), flags


# =============================================================================
# 1. Store-Open Probability Model
# =============================================================================


class _OpeningInputs:
    def __init__(self, panel: NeuralPanelData):
        s = panel.n_stores
        cut = panel.cutoff
        self.cut = cut
        self.h = panel.horizon
        self.nstore = s
        dates = pd.DatetimeIndex(panel.dates[: cut + self.h])
        raw = panel.sales[:cut].reshape(cut, s, -1)
        self.valid = np.isfinite(raw).any(-1)
        self.active = np.nansum(raw, -1) > 0
        schedule = panel.promos[: cut + self.h].reshape(cut + self.h, s, -1)
        self.total = schedule.sum(-1)
        self.share = (schedule > 0).mean(-1)
        self.chain = (self.total > 0).mean(-1)
        weekday = dates.dayofweek.to_numpy()
        self.dates = np.column_stack(
            (
                np.eye(7)[weekday],
                (dates.month == 1) & (dates.day == 1),
                (dates.month == 12) & (dates.day == 25),
                (dates.month == 12) & (dates.day >= 24),
                dates.day / 31.0,
            )
        ).astype("float32")
        self.open_prefix = np.concatenate([np.zeros((1, s)), np.cumsum(self.active, axis=0)])
        self.schedule_prefix = np.concatenate([np.zeros((1, s)), np.cumsum(self.total > 0, axis=0)])

    def features(self, t: np.ndarray, s: np.ndarray, origin: np.ndarray) -> np.ndarray:
        empty = self.total[t, s] == 0
        before = np.zeros_like(t)
        after = np.zeros_like(t)
        left = empty.copy()
        right = empty.copy()
        for offset in range(1, 24):
            left = left & (self.total[t - offset, s] == 0)
            limit = t + offset < origin + self.h
            right = right & limit & (self.total[np.minimum(t + offset, origin + self.h - 1), s] == 0)
            before += left
            after += right
        cols = [
            np.log1p(self.total[t, s]) / 5.0,
            self.share[t, s],
            self.chain[t],
            np.log1p(before),
            np.log1p(after),
            np.log1p(before + after),
            self.dates[t, 7:10],
            self.schedule_prefix[origin + self.h, s] / np.maximum(origin + self.h, 1),
            self.chain[t] * (before + after == 0),
            (t == origin + self.h - 1),
        ]
        for k in (1, 7, 35):
            cols.append((self.open_prefix[origin, s] - self.open_prefix[origin - k, s]) / k)
        return np.column_stack(cols).astype("float32")


def predict_store_open_probability(
    panel: NeuralPanelData,
    seed: int = 2026,
    steps: int = 720,
    threads: int = 4,
) -> np.ndarray:
    """Trả về ma trận xác suất mở cửa `(horizon, n_stores)` cho từng ngày dự báo."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = _OpeningInputs(panel)
    earliest = max(120, panel.cutoff - 720)
    targets, stores = np.where(data.valid[earliest : panel.cutoff])
    targets = targets + earliest
    t = np.tile(targets, 4)
    s = np.tile(stores, 4)
    origin = t - rng.integers(data.h, size=len(t))
    xx = torch.from_numpy(data.features(t, s, origin))
    yy = torch.from_numpy(data.active[t, s].astype("float32"))

    model = nn.Sequential(nn.Linear(xx.shape[1], 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0002)

    groups = [np.flatnonzero(data.total[t, s] == 0), np.flatnonzero(data.total[t, s] > 0)]
    if not all(len(g) > 0 for g in groups):
        return np.ones((data.h, data.nstore), dtype=np.float32)
    freq = np.array([len(g) for g in groups], dtype=np.float64) / len(t)

    for _ in range(steps):
        a = rng.choice(groups[0], size=192, replace=True)
        b = rng.choice(groups[1], size=192, replace=True)
        idx = np.r_[a, b]
        logits = model(xx[idx]).squeeze(-1)
        losses = F.binary_cross_entropy_with_logits(logits, yy[idx], reduction="none")
        loss = freq[0] * losses[: len(a)].mean() + freq[1] * losses[len(a) :].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    t_fut = np.repeat(np.arange(panel.cutoff, panel.cutoff + data.h), data.nstore)
    s_fut = np.tile(np.arange(data.nstore), data.h)
    model.eval()
    with torch.inference_mode():
        prob = torch.sigmoid(model(torch.from_numpy(data.features(t_fut, s_fut, np.full_like(t_fut, panel.cutoff))))).numpy()
    return prob.reshape(data.h, data.nstore).astype(np.float32)


# =============================================================================
# 2. Direct Hurdle Panel Network (Hurdle & Hurdle-Matched)
# =============================================================================


class _StoreHistory:
    def __init__(self, panel: NeuralPanelData, data_dir: Path):
        self.cutoff = panel.cutoff
        self.horizon = panel.horizon
        self.nstore, self.nfam = panel.n_stores, panel.n_families
        shape = (-1, self.nstore, self.nfam)
        sales = panel.sales[: self.cutoff].reshape(shape)
        opened = np.nansum(sales, axis=-1) > 0
        self.valid = np.isfinite(sales) & opened[:, :, None]
        self.opened = opened
        self.log = np.where(self.valid, np.log1p(np.clip(sales, 0.0, None)), 0.0).astype(np.float32)
        self.schedule = np.log1p(np.clip(panel.promos[: self.cutoff + self.horizon].reshape(shape), 0.0, None))
        self.schedule_family = self.schedule.mean(axis=1)
        self.sales_totals = {d: _cumulative(self.log, d) for d in (1, 7)}
        self.counts = {d: _cumulative(self.valid.astype(np.float32), d) for d in (1, 7)}
        self.promo_total = _cumulative(self.schedule[: self.cutoff] * self.valid)
        promo_day = (self.schedule[: self.cutoff] > 0) & self.valid
        self.promo_sales = _cumulative(self.log * promo_day)
        self.promo_count = _cumulative(promo_day.astype(np.float32))
        self.square = _cumulative(self.log**2)
        family_mean = self.log.sum(axis=1) / np.maximum(1.0, self.valid.sum(axis=1))
        self.family_total = _cumulative(family_mean)
        self.family_week = _cumulative(family_mean, 7)
        self.calendar, self.holiday = _known_calendar(panel, data_dir)
        dates = pd.DatetimeIndex(panel.dates)
        self.dow = dates.dayofweek.to_numpy()
        self.month = dates.month.to_numpy() - 1
        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.store_kind = pd.Categorical(meta["type"]).codes.copy().astype(np.int64)
        self.peer_daily = []
        self.peer_week = []
        for kind in sorted(set(self.store_kind)):
            subset = self.store_kind == kind
            mean_log = self.log[:, subset].sum(axis=1) / np.maximum(1.0, self.valid[:, subset].sum(axis=1))
            self.peer_daily.append(_cumulative(mean_log))
            self.peer_week.append(_cumulative(mean_log, 7))
        self.peer_daily = np.stack(self.peer_daily)
        self.peer_week = np.stack(self.peer_week)

    def features(self, origin: np.ndarray, target: np.ndarray, store: np.ndarray):
        weekday_end = origin + (target - origin) % 7

        def diff(prefix, end, back):
            return prefix[end, store] - prefix[np.maximum(end - back, 0), store]

        def mean(end, n, stride=1):
            totals, counts = self.sales_totals[stride], self.counts[stride]
            left = np.maximum(end - stride * n, end % stride)
            return (totals[end, store] - totals[left, store]) / np.maximum(1.0, counts[end, store] - counts[left, store])

        daily = {n: mean(origin, n) for n in (3, 7, 14, 28, 56, 91, 182, 365)}
        weekly = {n: mean(weekday_end, n, 7) for n in (2, 4, 8, 13, 26)}
        mu = daily[28]
        p = self.schedule[target, store]
        family_p = self.schedule_family[target]
        prior = diff(self.promo_total, origin, 28) / np.maximum(1.0, diff(self.counts[1], origin, 28))
        vec = [
            mu,
            *[daily[k] - mu for k in (3, 7, 14, 56, 91, 182, 365)],
            *[weekly[k] - mu for k in (2, 4, 8, 13, 26)],
            p,
            p - family_p,
            family_p,
            p - prior,
            prior,
        ]
        for k in (1, 2, 3, 4):
            lag = weekday_end - 7 * k
            vec.extend((np.where(self.valid[lag, store], self.log[lag, store] - mu, 0.0), self.schedule[lag, store] - p))
        for n in (28, 91):
            count = diff(self.counts[1], origin, n)
            promo_n = diff(self.promo_count, origin, n)
            vec.extend(
                (
                    np.sqrt(np.maximum(0.0, diff(self.square, origin, n) / np.maximum(count, 1.0) - daily[n] ** 2)),
                    (diff(self.promo_sales, origin, n) + 3.0 * daily[n]) / (promo_n + 3.0) - mu,
                    promo_n / np.maximum(count, 1.0),
                )
            )
        for past in (364, 728):
            end = np.maximum(0, target - past + 8)
            vec.append(mean(end, 15) - mu)
        group = (self.family_total[origin] - self.family_total[origin - 28]) / 28.0
        weekly_group = (self.family_week[weekday_end] - self.family_week[weekday_end - 7 * 8]) / 8.0
        vec.extend(
            (
                group,
                weekly_group - group,
                self.schedule[np.maximum(0, target - 1), store] - p,
                self.schedule[np.minimum(origin + self.horizon - 1, target + 1), store] - p,
            )
        )
        kind = self.store_kind[store]
        peer = self.peer_daily
        peer_mu = (peer[kind, origin] - peer[kind, origin - 28]) / 28.0
        peer_wk = (self.peer_week[kind, weekday_end] - self.peer_week[kind, weekday_end - 56]) / 8.0
        vec.extend((peer_mu, peer_wk - peer_mu))
        for age in (364, 728):
            for width in (7, 35):
                end = np.maximum(target - age + width // 2 + 1, 0)
                peer_ly = (peer[kind, end] - peer[kind, np.maximum(end - width, 0)]) / width
                vec.append(peer_ly - peer_mu)
        for n in (7, 28):
            vec.append(diff(self.counts[1], origin, n) / n)
        x = np.stack(vec, axis=-1)
        lead = (target - origin + 1) / self.horizon
        context = np.concatenate((self.calendar[target], self.holiday[target, store], lead[:, None]), axis=1)
        ids = np.column_stack((store, self.dow[target], self.month[target], self.store_kind[store]))
        return x.astype("float32"), context.astype("float32"), ids

    def sampled_training(self, rng: np.random.Generator, n: int):
        target = rng.integers(max(200, self.cutoff - 1000), self.cutoff, n)
        recent = rng.random(n) < 0.48
        target[recent] = rng.integers(max(200, self.cutoff - 290), self.cutoff, int(recent.sum()))
        origin = target - rng.integers(self.horizon, size=n)
        store = rng.integers(self.nstore, size=n)
        keep = self.opened[target, store]
        target, origin, store = target[keep], origin[keep], store[keep]
        first = self.features(origin[:1], target[:1], store[:1])
        tensors = [np.empty((len(store), *a.shape[1:]), dtype=a.dtype) for a in first]
        for left in range(0, len(store), 512):
            sl = slice(left, left + 512)
            for dest, value in zip(tensors, self.features(origin[sl], target[sl], store[sl])):
                dest[sl] = value
        return [torch.from_numpy(a) for a in (*tensors, self.log[target, store], self.valid[target, store])]

    def test_features(self):
        target = np.repeat(np.arange(self.cutoff, self.cutoff + self.horizon), self.nstore)
        store = np.tile(np.arange(self.nstore), self.horizon)
        return [torch.from_numpy(a) for a in self.features(np.full_like(target, self.cutoff), target, store)]


class _RetailHurdleHistory(_StoreHistory):
    def __init__(self, panel: NeuralPanelData, data_dir: Path, matched: bool = False):
        super().__init__(panel, data_dir)
        pos = (self.log > 0).astype(np.float32)
        self.positive = {step: _cumulative(pos, step) for step in (1, 7)}
        self.pos_stores = _cumulative(pos.sum(axis=1))
        self.pos_units = _cumulative(self.log.sum(axis=1))
        self.store_open = _cumulative(self.opened.sum(axis=1).astype(np.float32))
        self.schedule_rolling = _cumulative(self.schedule)
        self.matched = matched
        if matched:
            cuts = np.log1p([0.5, 1.5, 3.5, 7.5, 15.5, 31.5, 63.5])
            self.bins = np.digitize(self.schedule, cuts).astype("uint8")
            self.count_in_bin = []
            self.sales_in_bin = []
            self.positive_in_bin = []
            for group in range(len(cuts) + 1):
                include = (self.bins[: self.cutoff] == group) & self.valid
                self.count_in_bin.append(_cumulative(include.astype(np.float32)))
                self.sales_in_bin.append(_cumulative(self.log * include))
                self.positive_in_bin.append(_cumulative(pos * include))
        fam_list = panel.families.tolist()
        staple = ("BEVERAGES", "GROCERY I", "PRODUCE", "DAIRY", "CLEANING", "BREAD/BAKERY", "PERSONAL CARE", "MEATS")
        self.staple = np.array([fam_list.index(k) for k in staple if k in fam_list], dtype=np.int64)

    def features(self, origin: np.ndarray, target: np.ndarray, store: np.ndarray):
        x, cal, cat = super().features(origin, target, store)
        w_end = origin + (target - origin) % 7
        v = []
        for end, n, step in ((origin, 7, 1), (origin, 28, 1), (origin, 91, 1), (w_end, 8, 7)):
            count = self.positive[step][end, store] - self.positive[step][end - n * step, store]
            total = self.sales_totals[step][end, store] - self.sales_totals[step][end - n * step, store]
            opened = self.counts[step][end, store] - self.counts[step][end - n * step, store]
            v.extend((count / np.maximum(opened, 1.0), total / np.maximum(count, 1.0)))
        for mid in (target - 364, target - 728):
            end = np.maximum(mid + 8, 0)
            start = np.maximum(mid - 7, 0)
            c = self.positive[1][end, store] - self.positive[1][start, store]
            n = self.counts[1][end, store] - self.counts[1][start, store]
            sales = self.sales_totals[1][end, store] - self.sales_totals[1][start, store]
            v.extend((c / np.maximum(n, 1.0), sales / np.maximum(c, 1.0)))
        for offset in (-7, -3, -1, 1, 3, 7):
            ix = np.minimum(np.maximum(target + offset, 0), origin + self.horizon - 1)
            v.append(self.schedule[ix, store] - self.schedule[target, store])
        for width in (4, 14, 28):
            end = np.minimum(target + 1 + width // 2, origin + self.horizon)
            total = self.schedule_rolling[end, store] - self.schedule_rolling[end - width, store]
            v.append(total / width - self.schedule[target, store])
        weeks = w_end[:, None] - np.arange(1, 5) * 7
        same = self.schedule[weeks, store[:, None]]
        v.extend((same.mean(axis=1) - self.schedule[target, store], same.std(axis=1)))
        for width in (7, 28):
            zn = self.store_open[origin] - self.store_open[origin - width]
            count = self.pos_stores[origin] - self.pos_stores[origin - width]
            amount = self.pos_units[origin] - self.pos_units[origin - width]
            v.extend((count / np.maximum(1.0, zn[:, None]), amount / np.maximum(1.0, count)))
        if self.matched:
            bins = self.bins[target, store]
            for days in (42, 182):
                shape = bins.shape
                n_arr = np.zeros(shape, "float32")
                m_arr = np.zeros_like(n_arr)
                a_arr = np.zeros_like(n_arr)
                hi = np.zeros_like(n_arr)
                lo = np.zeros_like(n_arr)
                for k in range(len(self.count_in_bin)):
                    def _d(totals):
                        z = totals[k]
                        return z[origin, store] - z[np.maximum(0, origin - days), store]

                    nk = _d(self.count_in_bin)
                    n_arr += nk * (bins == k)
                    m_arr += _d(self.sales_in_bin) * (bins == k)
                    a_arr += _d(self.positive_in_bin) * (bins == k)
                    hi += nk * (bins < k)
                    lo += nk * (bins > k)
                v.extend((n_arr / days, a_arr / (n_arr + 1.0), m_arr / (a_arr + 1.0), m_arr / (n_arr + 1.0) - x[:, :, 0], (hi - lo) / days))
        return np.concatenate((x, np.stack(v, -1)), axis=-1).astype("float32"), cal, cat


class _HurdleNet(nn.Module):
    def __init__(self, hist: _RetailHurdleHistory, nfeat: int, ncal: int):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.register_buffer("family_ids", torch.arange(f))
        self.register_buffer("staple", torch.from_numpy(hist.staple))
        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 6)
        self.store = nn.Embedding(s, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.family_read = nn.Parameter(torch.zeros(f, 2, 48))
        self.context = nn.Sequential(nn.Linear(ncal + 12 + 6 + 4 + 4 + 4 * f, 80), nn.SiLU(), nn.Linear(80, 48))
        self.traffic = nn.Linear(48, 1)
        self.local = nn.Sequential(nn.Linear(nfeat + 22, 80), nn.SiLU(), nn.Linear(80, 48))
        self.layer = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 80), nn.SiLU(), nn.Dropout(0.04), nn.Linear(80, 48))
        self.head = nn.Sequential(nn.Linear(49, 48), nn.SiLU(), nn.Linear(48, 2))
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x, calendar, ids):
        n, f = x.shape[:2]
        sel = x[:, :, [0, 1, 10, 13]].flatten(1)
        joint = self.context(
            torch.cat(
                (calendar, self.store(ids[:, 0]), self.weekday(ids[:, 1]), self.month(ids[:, 2]), self.store_kind(ids[:, 3]), sel),
                dim=-1,
            )
        )
        traffic = self.traffic(joint).squeeze(-1)
        f_emb = self.families(self.family_ids).expand(n, -1, -1)
        s_emb = self.series(f * ids[:, 0, None] + self.family_ids)
        h = self.local(torch.cat((x, f_emb, s_emb), -1)) + joint[:, None, :]
        h = h + self.layer(h)
        z = self.skip(x) + self.head(torch.cat((h, traffic[:, None, None].expand(-1, f, 1)), -1))
        z = z + torch.einsum("bfh,fkh->bfk", h, self.family_read)
        return z[:, :, 0], F.softplus(z[:, :, 1]), traffic


def predict_neural_hurdle(
    panel: NeuralPanelData,
    data_dir: str | Path,
    matched: bool = False,
    steps: int = 3800,
    samples: int = 90000,
    seed: int = 411,
    threads: int = 4,
) -> np.ndarray:
    """Huấn luyện mạng Hurdle trực tiếp trên panel và trả về dự báo `sales` kích thước `(horizon, n_series)`."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _RetailHurdleHistory(panel, Path(data_dir), matched=matched)
    x, cal, ids, tgt, valid = hist.sampled_training(rng, samples)
    batch_test = hist.test_features()
    net = _HurdleNet(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.005)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    for _ in range(steps):
        row = torch.randint(len(x), (80,))
        xx = x[row]
        yy = tgt[row]
        vv = valid[row]
        incidence = (yy > 0).float()
        sale_logit, positive, traffic = net(xx, cal[row], ids[row])
        pred = torch.sigmoid(sale_logit) * positive
        traffic_y = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(sale_logit, incidence, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        sale_loss = ((positive - yy).square() * incidence).sum() / incidence.sum().clamp_min(1)
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.12 * (traffic - traffic_y).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sch.step()

    net.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(batch_test[0]), 96):
            occ, pos, _ = net(*(v[i : i + 96] for v in batch_test))
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


# =============================================================================
# 3. Structural Spline-Knot Panel Factor Network
# =============================================================================


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def _prepare_factor_data(panel: NeuralPanelData, data_dir: Path, span: int = 760, spacing: int = 27):
    nstore, nfamily = panel.n_stores, panel.n_families
    start = max(0, panel.cutoff - span)
    end = panel.cutoff + panel.horizon
    raw = panel.sales[start : panel.cutoff].reshape(-1, nstore, nfamily)
    keep = np.isfinite(raw) & (np.nansum(raw, axis=2, keepdims=True) > 0)
    logs = np.where(keep, np.log1p(np.clip(raw, 0.0, None)), 0.0).astype("float32")

    info = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
    kind = pd.Categorical(info.type).codes
    state = pd.Categorical(info.state).codes
    cluster = pd.Categorical(info.cluster).codes

    calendar, holidays = _known_calendar(panel, data_dir)
    dates = pd.DatetimeIndex(panel.dates[start:end])
    theta = 2.0 * np.pi * dates.dayofyear.to_numpy() / 365.25
    day = dates.day.to_numpy()
    month_length = dates.days_in_month.to_numpy()
    semi_phase = np.where(day < 16, (day - 1) / 15.0, (day - 16) / np.maximum(month_length - 15.0, 1.0))
    calendar = np.column_stack(
        [
            calendar[start:end],
            *[f(k * theta) for k in (3, 4, 6, 9, 12) for f in (np.cos, np.sin)],
            *[f(k * 2.0 * np.pi * semi_phase) for k in (1, 2, 3) for f in (np.cos, np.sin)],
        ]
    ).astype("float32")
    h = holidays[start:end]
    common = np.concatenate((np.broadcast_to(calendar[:, None], (len(dates), nstore, calendar.shape[-1])), h), axis=-1)

    promo = np.log1p(np.clip(panel.promos[start:end].reshape(-1, nstore, nfamily), 0.0, None))
    same = np.empty_like(promo)
    for group in np.unique(kind):
        idx = kind == group
        same[:, idx] = promo[:, idx].mean(axis=1, keepdims=True)
    prep = np.stack(
        (
            promo,
            np.broadcast_to(promo.mean(axis=1, keepdims=True), promo.shape),
            same,
            np.broadcast_to(promo.mean(axis=2, keepdims=True), promo.shape),
        ),
        axis=-1,
    )
    for age in (7, 28):
        hist_p = np.concatenate([promo[:1].repeat(age, 0), promo]).cumsum(axis=0, dtype="float64")
        trailing = ((hist_p[age:] - hist_p[:-age]) / age).astype("float32")
        prep = np.concatenate((prep, trailing[:, :, :, None]), axis=-1)

    train_days = len(logs)
    last = train_days - 1 - spacing // 2
    knots = np.arange(last, -1, -spacing)[::-1].copy()
    positions = np.interp(np.arange(len(dates)), knots, np.arange(len(knots)))
    init = []
    for knot in knots:
        part = slice(max(0, knot - spacing), min(train_days, knot + spacing + 1))
        init.append(logs[part].sum(0) / keep[part].sum(0).clip(min=1))

    valid_store = keep.any(2)
    t, s = np.where(valid_store)
    age = train_days - 1 - t
    weights = (0.15 + 0.85 * np.exp2(-age / 110.0)).astype("float64")
    weights /= weights.sum()

    def _t(a):
        return torch.as_tensor(np.ascontiguousarray(a))

    arrays = dict(
        promo=_t(prep),
        common=_t(common),
        dow=_t(dates.dayofweek.to_numpy()),
        position=_t(positions.astype("float32")),
        kind=_t(kind.astype(int)),
        state=_t(state.astype(int)),
        cluster=_t(cluster.astype(int)),
        logs=_t(logs),
        valid=_t(keep),
        init=_t(np.stack(init).astype("float32")),
    )
    return arrays, t, s, weights


class _PanelFactorNet(nn.Module):
    def __init__(self, data: dict):
        super().__init__()
        self.data = data
        init = data["init"]
        _, nstore, nfamily = init.shape
        self.nfamily = nfamily
        self.level = nn.Parameter(init.clone())
        self.register_buffer("level_init", init.clone())
        self.week = nn.Parameter(torch.zeros(nstore, 7, nfamily))
        self.week_store = nn.Parameter(torch.zeros(nstore, 7))
        self.store = nn.Embedding(nstore, 12)
        self.kind = nn.Embedding(int(data["kind"].max()) + 1, 5)
        self.cluster = nn.Embedding(int(data["cluster"].max()) + 1, 6)
        self.state = nn.Embedding(int(data["state"].max()) + 1, 6)
        self.weekday = nn.Embedding(7, 5)
        self.loading = nn.Parameter(torch.zeros(nstore, nfamily, 5))
        self.family_loading = nn.Parameter(torch.zeros(nfamily, 5))
        self.store_network = _mlp(12 + 5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily * 2, 72, 5)
        self.family_network = _mlp(5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily, 80, nfamily)
        self.family = nn.Embedding(nfamily, 10)
        self.promo_network = _mlp(10 + 6 + 5 + 1 + 2, 40, 1)
        self.promo_slopes = nn.Parameter(torch.zeros(nstore, nfamily, 3))
        self.family_promo = nn.Parameter(torch.zeros(nfamily, 3))
        self.register_buffer("families", torch.arange(nfamily))

    def forward(self, t, s):
        d = self.data
        pos = d["position"][t]
        idx = pos.long()
        frac = (pos - idx)[:, None]
        level = (1.0 - frac) * self.level[idx, s] + frac * self.level[(idx + 1).clamp_max(len(self.level) - 1), s]
        p = d["promo"][t, s]
        cal = d["common"][t, s]
        dow = d["dow"][t]
        kind = self.kind(d["kind"][s])
        loc = torch.cat((kind, self.state(d["state"][s]), self.cluster(d["cluster"][s]), self.weekday(dow), cal), -1)
        traffic = self.store_network(torch.cat((self.store(s), loc, p[:, :, 0], p[:, :, 0] - p[:, :, 2]), -1))
        load = self.loading[s] + self.family_loading
        traffic_term = traffic[:, 0, None] + (traffic[:, None, :] * load).sum(-1)
        family_term = self.family_network(torch.cat((loc, p[:, :, 1]), -1))
        slopes = self.promo_slopes[s] + self.family_promo
        raw = p[:, :, 0]
        linear = (slopes * torch.stack((raw, (raw > 0).float(), raw - p[:, :, 2]), -1)).sum(-1)
        dow_vec = self.weekday(dow)[:, None, :].expand(-1, self.nfamily, -1)
        pfeat = torch.cat(
            (
                p,
                self.family(self.families).expand(len(t), -1, -1),
                dow_vec,
                level[:, :, None],
                (raw - p[:, :, 4])[:, :, None],
                (raw - p[:, :, 5])[:, :, None],
            ),
            -1,
        )
        local = self.promo_network(pfeat).squeeze(-1)
        return level + self.week[s, dow] + self.week_store[s, dow, None] + traffic_term + family_term + linear + local

    def penalty(self):
        delta = self.level[1:] - self.level[:-1]
        smooth = (delta.square() + 0.0025).sqrt().mean()
        return (
            0.047 * smooth
            + 0.009 * (self.level - self.level_init).square().mean()
            + 0.08 * self.week.square().mean()
            + 0.075 * self.promo_slopes.square().mean()
            + 0.06 * self.loading.square().mean()
        )


def predict_neural_factor(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 2800,
    seed: int = 161,
    span: int = 760,
    spacing: int = 27,
    threads: int = 4,
) -> np.ndarray:
    """Huấn luyện mạng Factor có nút spline xu hướng và trả về dự báo `sales` kích thước `(horizon, n_series)`."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, t, s, weight = _prepare_factor_data(panel, Path(data_dir), span=span, spacing=spacing)
    mod = _PanelFactorNet(data)
    specific = (mod.level, mod.week, mod.week_store, mod.loading, mod.promo_slopes, mod.family_loading, mod.family_promo)
    ids = set(map(id, specific))
    optim = torch.optim.AdamW(
        [
            {"params": list(specific), "lr": 0.024, "weight_decay": 0.0002},
            {"params": [p for p in mod.parameters() if id(p) not in ids], "lr": 0.0018, "weight_decay": 0.007},
        ]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=steps, eta_min=0.0003)

    for inds in rng.choice(len(t), size=(steps, 128), p=weight):
        tday = torch.as_tensor(t[inds])
        store = torch.as_tensor(s[inds])
        output = mod(tday, store)
        valid = data["valid"][tday, store]
        loss = ((output - data["logs"][tday, store]).square() * valid).sum() / valid.sum().clamp_min(1) + mod.penalty()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), 4.0)
        optim.step()
        schedule.step()

    mod.eval()
    days = len(data["logs"])
    stores = panel.n_stores
    t_fut = np.repeat(np.arange(days, days + panel.horizon), stores)
    s_fut = np.tile(np.arange(stores), panel.horizon)
    with torch.inference_mode():
        preds = torch.cat([mod(torch.as_tensor(t_fut[j : j + 128]), torch.as_tensor(s_fut[j : j + 128])) for j in range(0, len(t_fut), 128)])
    return np.expm1(preds.clamp(0.0, 18.0).numpy()).reshape(panel.horizon, -1)


# =============================================================================
# 4. Cross-Store Attention FamilyGraph Network
# =============================================================================


class _FamilyGraphHistory:
    def __init__(self, panel: NeuralPanelData, data_dir: Path):
        self.cutoff = panel.cutoff
        self.nstore, self.nfam = panel.n_stores, panel.n_families
        self.h = panel.horizon
        sales = panel.sales[: self.cutoff].reshape(self.cutoff, self.nstore, self.nfam)
        valid = np.isfinite(sales) & (np.nansum(sales, axis=-1) > 0)[:, :, None]
        self.valid = valid.transpose(0, 2, 1)
        self.unit = np.where(self.valid, np.log1p(np.clip(sales.transpose(0, 2, 1), 0.0, None)), 0.0).astype(np.float32)
        self.promo = np.log1p(np.clip(panel.promos[: self.cutoff + self.h].reshape(-1, self.nstore, self.nfam), 0.0, None)).transpose(0, 2, 1)
        self.chain = self.promo.mean(-1)
        self.std = self.promo.std(-1).mean(-1)
        self.high = np.quantile(self.promo, 0.9, axis=2).astype("float32")
        self.sums = {}
        vals = {
            "unit": self.unit,
            "observed": self.valid.astype(np.float32),
            "pos": (self.unit > 0).astype(np.float32),
            "square": self.unit**2,
            "promo": self.promo[: self.cutoff] * self.valid,
            "promoted": ((self.promo[: self.cutoff] > 0) & self.valid).astype(np.float32),
            "onpromo": self.unit * (self.promo[: self.cutoff] > 0),
            "sales_promo": self.unit * self.promo[: self.cutoff],
            "promo_square": (self.promo[: self.cutoff] ** 2) * self.valid,
        }
        for key, values in vals.items():
            for stride in ([1, 7] if key in ("unit", "observed", "pos", "promo") else [1]):
                self.sums[key, stride] = _cumulative(values, stride)

        self.calendar, self.holiday = _known_calendar(panel, data_dir)
        dt = pd.DatetimeIndex(panel.dates)
        self.dow = dt.weekday.to_numpy()
        cyc = (dt.dayofyear.to_numpy()[:, None] - np.arange(0, 365, 10) + 182) % 365 - 182
        self.cal = np.column_stack(
            [self.calendar, np.exp(-0.5 * (cyc / 10.0) ** 2), np.eye(7)[self.dow], np.eye(31)[dt.day.to_numpy() - 1]]
        ).astype("float32")
        store = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.meta = np.column_stack([pd.get_dummies(store[c]).to_numpy() for c in ("state", "type", "cluster")]).astype("float32")
        basket = [
            "BEVERAGES", "BREAD/BAKERY", "CLEANING", "DAIRY", "DELI", "EGGS", "FROZEN FOODS",
            "GROCERY I", "HOME CARE", "MEATS", "PERSONAL CARE", "POULTRY", "PRODUCE", "SCHOOL AND OFFICE SUPPLIES",
        ]
        fam_list = panel.families.tolist()
        self.basket = np.array([fam_list.index(k) for k in basket if k in fam_list], dtype=np.int64)

    def features(self, target: np.ndarray, origin: np.ndarray, fam: np.ndarray, damage: np.ndarray | None = None):
        def total(key, end, n, stride=1):
            end = end.clip(min=0)
            start = np.maximum(end - n * stride, end % stride)
            ptr = self.sums[key, stride]
            return ptr[end, fam] - ptr[start, fam]

        def average(key, end, n, stride=1):
            return total(key, end, n, stride) / total("observed", end, n, stride).clip(min=1.0)

        week = origin + (target - origin) % 7
        mu = average("unit", origin, 28)
        pos = average("pos", origin, 28)
        x = [mu, pos]
        for n in (3, 7, 14, 56, 91, 182, 365):
            x.extend([average("unit", origin, n) - mu, average("pos", origin, n) - pos])
        for n in (2, 4, 8, 13, 26):
            x.extend([average("unit", week, n, 7) - mu, average("pos", week, n, 7) - pos])
        for n in (28, 91):
            pcount = total("promoted", origin, n)
            x.extend(
                [
                    np.sqrt(np.maximum(0.0, average("square", origin, n) - average("unit", origin, n) ** 2)),
                    (total("onpromo", origin, n) + 4.0 * mu) / (pcount + 4.0) - mu,
                    pcount / total("observed", origin, n).clip(min=1.0),
                ]
            )
        for lag in (364, 728):
            previous = average("unit", origin - lag, 28)
            for width in (7, 21, 49):
                prev = average("unit", target - lag + width // 2 + 1, width)
                x.extend([prev - mu, prev - previous])
        p = self.promo[target, fam]
        b = self.promo[target[:, None], self.basket].transpose(0, 2, 1)
        chain = self.chain[target, fam]
        spread = self.std[target]
        if damage is not None:
            p = np.where(damage[:, None], self.high[target, fam, None], p)
            b = np.where(damage[:, None, None], self.high[target[:, None], self.basket][:, None, :], b)
            chain = np.where(damage, self.high[target, fam], chain)
            spread = np.where(damage, 0.0, spread)
        past = np.stack([self.promo[target - 7 * k, fam] for k in range(1, 5)], axis=-1)
        x.extend(
            [
                p,
                p - chain[:, None],
                p - average("promo", origin, 28),
                average("promo", origin, 28),
                p - np.median(past, axis=-1),
                self.promo[target - 1, fam] - p,
                self.promo[np.minimum(origin + self.h - 1, target + 1), fam] - p,
                total("observed", origin, 28) / 28.0,
            ]
        )
        for n in (56, 182):
            promo_mu = average("promo", origin, n)
            variance = np.maximum(0.0, average("promo_square", origin, n) - promo_mu**2)
            covariance = average("sales_promo", origin, n) - average("unit", origin, n) * promo_mu
            x.extend([promo_mu, np.sqrt(variance), covariance])
        for days in (7, 14, 28, 56):
            age = target[:, None] - np.arange(1, days // 7 + 1) * 7
            weekly_promo = self.promo[age, fam[:, None]].mean(axis=1)
            x.append(weekly_promo - p)
        for width in (7, 21, 49):
            school_phase = average("unit", target - 364 + width // 2 + 1, width) - average("unit", origin - 364, 28)
            recent = average("unit", origin, 7) - mu
            x.append(school_phase - recent)

        nums = np.concatenate([np.stack(x, -1), b, self.holiday[target]], -1)
        cal = np.column_stack([self.cal[target], (target - origin) / self.h, spread, self.chain[target].mean(1)])
        return nums.astype("float32"), cal.astype("float32"), fam

    def training(self, rng: np.random.Generator, samples: int):
        lows = np.where(rng.random(samples) < 0.5, max(400, self.cutoff - 290), max(400, self.cutoff - 1030))
        target = rng.integers(lows, self.cutoff)
        origin = target - rng.integers(self.h, size=samples)
        fam = rng.integers(self.nfam, size=samples)
        arrays = []
        for j in range(0, samples, 256):
            sl = slice(j, j + 256)
            batch = self.features(target[sl], origin[sl], fam[sl], rng.random(len(fam[sl])) < 0.05)
            if not arrays:
                arrays = [np.empty((samples, *v.shape[1:]), dtype=("float16" if v.dtype == np.float32 else v.dtype)) for v in batch]
            for arr, v in zip(arrays, batch):
                arr[sl] = v
        return [torch.from_numpy(v) for v in (*arrays, self.unit[target, fam], self.valid[target, fam])]


class _FamilyGraphNet(nn.Module):
    def __init__(self, nx: int, ncal: int, meta: np.ndarray, nfam: int):
        super().__init__()
        ns = len(meta)
        self.register_buffer("meta", torch.from_numpy(meta))
        self.store = nn.Parameter(torch.randn(ns, 12) * 0.3)
        self.family = nn.Embedding(nfam, 16)
        self.sf = nn.Parameter(torch.randn(nfam, ns, 6) * 0.15)
        self.clock = nn.Sequential(nn.Linear(ncal + 16, 48), nn.SiLU(), nn.Linear(48, 32))
        self.local = nn.Sequential(nn.Linear(nx + meta.shape[-1] + 12 + 6 + 16, 80), nn.SiLU(), nn.Linear(80, 56))
        self.q = nn.Linear(56, 24)
        self.k = nn.Linear(56, 24)
        self.v = nn.Linear(56, 48)
        self.pair = nn.Parameter(torch.zeros(4, ns, ns))
        self.hidden = nn.Sequential(nn.Linear(56 + 48 + 32, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.06), nn.Linear(96, 56), nn.SiLU())
        self.family_head = nn.Embedding(nfam, 56 * 3)
        nn.init.zeros_(self.family_head.weight)
        self.head = nn.Linear(56, 3)
        self.linear = nn.Linear(nx, 2)
        self.selector = nn.Linear(56, 10)
        for mod in (self.selector, self.head, self.linear):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(self, x, cal, fam):
        b, ns, _ = x.shape
        x = x.float()
        cal = cal.float()
        f = self.family(fam)
        shared = self.clock(torch.cat([cal, f], -1))
        st = torch.cat([self.meta, self.store], -1).expand(b, -1, -1)
        h = self.local(torch.cat([x, st, self.sf[fam], f[:, None].expand(-1, ns, -1)], -1))
        q = self.q(h).reshape(b, ns, 4, 6).transpose(1, 2)
        k = self.k(h).reshape(b, ns, 4, 6).permute(0, 2, 3, 1)
        v = self.v(h).reshape(b, ns, 4, 12).transpose(1, 2)
        scores = (q @ k) / (6.0**0.5) + self.pair
        neighbors = (scores.softmax(-1) @ v).transpose(1, 2).reshape(b, ns, 48)
        h = self.hidden(torch.cat([h, neighbors, shared[:, None].expand(-1, ns, -1)], -1))
        heads = self.head(h) + torch.einsum("bsh,bhk->bsk", h, self.family_head(fam).reshape(b, 56, 3))
        linear = self.linear(x)
        probability = heads[:, :, 0] + linear[:, :, 0]
        magnitude = heads[:, :, 1] + linear[:, :, 1]

        sel = self.selector(h).reshape(b, ns, 2, 5).softmax(-1)
        valid_logs = x[:, :, [0]] + x[:, :, [4, 8, 16, 18, 22]]
        rates = x[:, :, [1]] + x[:, :, [5, 9, 17, 19, 23]]
        level = (sel[:, :, 0] * valid_logs).sum(-1)
        rate = (sel[:, :, 1] * rates).sum(-1).clamp(0.025, 0.975)
        probability = probability + torch.logit(rate)
        magnitude = magnitude + level / rate.clamp_min(0.08)
        estimate = torch.sigmoid(probability) * magnitude + heads[:, :, 2]
        return estimate, probability, magnitude


def predict_neural_graph(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 3400,
    samples: int = 44000,
    batch_size: int = 44,
    seed: int = 721,
    threads: int = 4,
) -> np.ndarray:
    """Huấn luyện mạng Cross-Store Attention (`FamilyGraph`) và trả về dự báo `sales` kích thước `(horizon, n_series)`."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hist = _FamilyGraphHistory(panel, Path(data_dir))
    x, cal, fam, labels, valid = hist.training(rng, samples)
    model = _FamilyGraphNet(x.shape[-1], cal.shape[-1], hist.meta, hist.nfam)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)

    for _ in range(steps):
        idx = torch.randint(len(fam), (batch_size,))
        pred, logit, positive = model(x[idx], cal[idx], fam[idx])
        y = labels[idx]
        active = (y > 0).float()
        ce = F.binary_cross_entropy_with_logits(logit, active, reduction="none")
        err = (pred - y).square() + 0.09 * ce + 0.09 * (positive - y).square() * active
        loss = (err * valid[idx]).sum() / valid[idx].sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()

    day = np.repeat(np.arange(panel.cutoff, panel.cutoff + hist.h), hist.nfam)
    f = np.tile(np.arange(hist.nfam), hist.h)
    raw = hist.features(day, np.full_like(day, panel.cutoff), f)
    model.eval()
    with torch.inference_mode():
        pred = np.concatenate([model(*(torch.from_numpy(t[i : i + 32]) for t in raw))[0].numpy() for i in range(0, len(day), 32)])
    return np.expm1(pred.clip(0.0, 16.0)).reshape(hist.h, hist.nfam, hist.nstore).transpose(0, 2, 1).reshape(hist.h, -1)


# =============================================================================
# 5. Direct Multi-Scale Residual Panel Network
# =============================================================================


class _DirectPanelNet(nn.Module):
    """Mạng Direct dự báo trực tiếp `log1p(sales)` dùng neo đa thang thời gian + ngữ cảnh liên ngành."""

    def __init__(self, hist: _StoreHistory, nfeat: int, ncal: int):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.register_buffer("family_ids", torch.arange(f))
        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 8)
        self.store = nn.Embedding(s, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.context = nn.Sequential(nn.Linear(ncal + 12 + 6 + 4 + 4 + 4 * f, 96), nn.SiLU(), nn.Linear(96, 56))
        self.local = nn.Sequential(nn.Linear(nfeat + 24, 96), nn.SiLU(), nn.Linear(96, 56))
        self.block1 = nn.Sequential(nn.LayerNorm(56), nn.Linear(56, 96), nn.SiLU(), nn.Dropout(0.06), nn.Linear(96, 56))
        self.block2 = nn.Sequential(nn.LayerNorm(56), nn.Linear(56, 96), nn.SiLU(), nn.Dropout(0.06), nn.Linear(96, 56))
        self.anchor_gate = nn.Linear(56, 5)
        self.head = nn.Linear(56, 1)
        self.family_head = nn.Parameter(torch.zeros(f, 56))
        self.linear = nn.Linear(nfeat, 1)
        for mod in (self.anchor_gate, self.head, self.linear):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(self, x, calendar, ids):
        n, f = x.shape[:2]
        sel = x[:, :, [0, 1, 10, 13]].flatten(1)
        joint = self.context(
            torch.cat(
                (calendar, self.store(ids[:, 0]), self.weekday(ids[:, 1]), self.month(ids[:, 2]), self.store_kind(ids[:, 3]), sel),
                dim=-1,
            )
        )
        f_emb = self.families(self.family_ids).expand(n, -1, -1)
        s_emb = self.series(f * ids[:, 0, None] + self.family_ids)
        h = self.local(torch.cat((x, f_emb, s_emb), -1)) + joint[:, None, :]
        h = h + self.block1(h)
        h = h + self.block2(h)

        # Neo đa thang thời gian: [mu_28, daily_7, daily_14, weekly_4, weekly_8]
        mu = x[:, :, [0]]
        anchors = torch.cat((mu, mu + x[:, :, [2, 3, 9, 10]]), dim=-1)
        base = (self.anchor_gate(h).softmax(-1) * anchors).sum(-1)
        delta = self.head(h).squeeze(-1) + torch.einsum("bfh,fh->bf", h, self.family_head) + self.linear(x).squeeze(-1)
        return F.softplus(base + delta)


def predict_neural_direct(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 3600,
    samples: int = 90000,
    seed: int = 907,
    threads: int = 4,
) -> np.ndarray:
    """Huấn luyện mạng Direct đa thang trên panel và trả về dự báo `sales` kích thước `(horizon, n_series)`."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _StoreHistory(panel, Path(data_dir))
    x, cal, ids, tgt, valid = hist.sampled_training(rng, samples)
    batch_test = hist.test_features()
    net = _DirectPanelNet(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    for _ in range(steps):
        row = torch.randint(len(x), (80,))
        pred = net(x[row], cal[row], ids[row])
        yy = tgt[row]
        vv = valid[row]
        err = (pred - yy).square() + 0.08 * F.smooth_l1_loss(pred, yy, reduction="none", beta=0.5)
        loss = (err * vv).sum() / vv.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sch.step()

    net.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(batch_test[0]), 96):
            preds.append(net(*(v[i : i + 96] for v in batch_test)))
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


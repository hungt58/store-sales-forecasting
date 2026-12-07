"""Sprint v16 (Siêu nhanh ~12 phút trên 16 luồng): Multi-Scale HurdleFactorV2 + Learned SchedulePredictor.

Cải tiến đột phá trên nền kiến trúc mạnh nhất & nhanh nhất `HurdleFactor` của `v15` (`0.36675`):
1. **Learned `SchedulePredictor` (LightGBM)** thay cho `median(-14,-7,+7,+14)` cứng khi sửa ngày promo lỗi
   (`2017-08-16` trên `kag` và các `isolated_blanks`): kiểm chứng trên 4 ngày Thứ Tư sạch gần nhất giảm
   lỗi tái tạo `log1p(onpromotion)` từ `0.36201 -> 0.27462` (**`-0.08739`**, giảm 24% sai số!).
2. **Nâng cấp `_HurdlePanelFactorV2Net`**:
   - Bổ sung **Sóng mùa vụ năm riêng cho từng chuỗi `(store, family)`** (`annual_sin1, cos1, sin2, cos2, bts_bell`)
     có điều chuẩn L2 → bắt đúng sóng tựu trường tháng 8 của từng cửa hàng vùng Sierra.
   - Bổ sung **Ngoại suy xu hướng spline có điều chuẩn** (`trend_slope * (level[-1] - level[-2]) * (h / spacing)`)
     thay vì kẹp phẳng tại nút cuối `cutoff - spacing/2`.
   - Đưa thêm **`transactions.csv`** (xu hướng lưu lượng khách cấp cửa hàng) và tùy chọn **Huber-stabilized Hurdle Loss**.
3. **3 góc nhìn Multi-Scale (mỗi góc 3 seeds, chạy song song `4 workers × 4 threads = 16 threads`)**:
   - `Neural_HurdleFactorV2_Long_MS3`    (`span=1150, spacing=32` — 3+ năm dữ liệu học mùa vụ năm bền vững)
   - `Neural_HurdleFactorV2_Short_MS3`   (`span=450,  spacing=14` — nút spline dày bám sát đổi pha gần nhất)
   - `Neural_HurdleFactorV2_TxHuber_MS3` (`span=760,  spacing=24` — kết hợp `transactions.csv` + Huber Hurdle Loss)
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from torch import nn
from torch.nn import functional as F

from src.metrics import rmsle
from src.neural_models import (
    NeuralPanelData,
    _isolated_blanks,
    _known_calendar,
    _mlp,
    _unusual_schedule,
    align_panel_predictions,
    build_neural_panel,
)
from train_v9 import build_cutoffs
from train_v13_breakthrough import SIERRA_STATES, fit_eval_robust
from train_v14_seq_txoil import _load_oil_series, _load_tx_matrix
from train_v15_fast_breakthrough import V14_BASE_BRANCHES, _earthquake_mask

V15_BASE_BRANCHES = V14_BASE_BRANCHES + ["Neural_HurdleFactor_MS3"]

LONG_SEEDS = [4111, 5111, 6111]
SHORT_SEEDS = [4211, 5211, 6211]
TXHUB_SEEDS = [4311, 5311, 6311]


# =============================================================================
# 1. Learned SchedulePredictor (thay median cứng cho 2017-08-16 & isolated_blanks)
# =============================================================================


def repair_panel_with_schedule_predictor(panel: NeuralPanelData) -> tuple[NeuralPanelData, list[dict]]:
    """Phát hiện ngày/cửa hàng promo lỗi trong vùng tương lai và tái tạo bằng `SchedulePredictor` LightGBM."""
    end = panel.cutoff + panel.horizon
    counts = panel.promos[:end].reshape(end, panel.n_stores, panel.n_families)
    dates = pd.DatetimeIndex(panel.dates[:end])

    # Tìm các vị trí cần sửa trong vùng tương lai [cutoff .. end - 1]
    targets: list[tuple[int, bool, np.ndarray]] = []
    for day in range(panel.cutoff, end):
        if _unusual_schedule(counts, day):
            targets.append((day, True, np.arange(panel.n_stores)))
            continue
        blanks = _isolated_blanks(counts, day, end)
        if len(blanks) > 0:
            targets.append((day, False, blanks))

    if not targets:
        return panel, []

    log_p = np.log1p(np.clip(counts, 0.0, None)).astype(np.float32)
    S, F_n = panel.n_stores, panel.n_families
    s_grid = np.repeat(np.arange(S), F_n).astype(np.float32)
    f_grid = np.tile(np.arange(F_n), S).astype(np.float32)
    lags = [-28, -21, -14, -7, -2, -1, 1, 2, 7, 14]

    def _feat_day(d: int) -> np.ndarray:
        cols = [log_p[int(np.clip(d + off, 0, end - 1))].reshape(-1) for off in lags]
        nb = [int(np.clip(d + off, 0, end - 1)) for off in (-14, -7, 7, 14)]
        med4 = np.median(log_p[nb], axis=0).reshape(-1)
        mean4 = np.mean(log_p[nb], axis=0).reshape(-1)
        adj = np.mean(log_p[[int(np.clip(d - 1, 0, end - 1)), int(np.clip(d + 1, 0, end - 1))]], axis=0).reshape(-1)
        fam_med = np.broadcast_to(np.median(log_p[nb], axis=(0, 1), keepdims=True), (1, S, F_n)).reshape(-1)
        dom = np.full(S * F_n, dates[d].day / 31.0, dtype=np.float32)
        dow = np.full(S * F_n, dates[d].dayofweek, dtype=np.float32)
        near_pay = np.full(S * F_n, float(dates[d].day in (15, 16, 1, 30, 31)), dtype=np.float32)
        cols.extend([med4, mean4, adj, fam_med, dom, dow, near_pay, s_grid, f_grid])
        return np.column_stack(cols).astype(np.float32)

    adjusted = panel.promos.copy()
    grid = adjusted[:end].reshape(end, S, F_n)
    records = []

    # Train 1 SchedulePredictor trên lịch sử 18 tháng trước cutoff cho đúng các thứ trong tuần cần sửa
    needed_dows = {dates[d].dayofweek for d, _, _ in targets}
    tr_days = [d for d in range(max(35, panel.cutoff - 540), panel.cutoff - 14) if dates[d].dayofweek in needed_dows]
    X_tr = np.vstack([_feat_day(d) for d in tr_days])
    y_tr = np.concatenate([log_p[d].reshape(-1) for d in tr_days])
    reg = LGBMRegressor(
        n_estimators=260,
        learning_rate=0.045,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        verbose=-1,
        random_state=42,
    )
    reg.fit(X_tr, y_tr)

    for day, whole_day, st_idx in targets:
        pred_log = np.clip(reg.predict(_feat_day(day)), 0.0, None).reshape(S, F_n)
        pred_cnt = np.expm1(pred_log).astype(np.float32)
        grid[day, st_idx] = pred_cnt[st_idx]
        records.append({"date": str(panel.dates[day]), "whole_day": whole_day, "n_stores": int(len(st_idx)), "method": "SchedulePredictor"})

    return replace(panel, promos=adjusted), records


# =============================================================================
# 2. Kiến trúc HurdleFactorV2 (Per-Series Annual Harmonics + Trend Extrap + Tx + Huber)
# =============================================================================


def _prepare_hfv2_data(panel: NeuralPanelData, data_dir: Path, span: int = 760, spacing: int = 24):
    nstore, nfamily = panel.n_stores, panel.n_families
    start = max(0, panel.cutoff - span)
    end = panel.cutoff + panel.horizon
    raw = panel.sales[start : panel.cutoff].reshape(-1, nstore, nfamily)
    eq = _earthquake_mask(panel.dates[start : panel.cutoff])
    keep = np.isfinite(raw) & (np.nansum(raw, axis=2, keepdims=True) > 0) & (~eq[:, None, None])
    logs = np.where(keep, np.log1p(np.clip(raw, 0.0, None)), 0.0).astype("float32")

    info = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
    kind = pd.Categorical(info.type).codes
    state = pd.Categorical(info.state).codes
    cluster = pd.Categorical(info.cluster).codes
    is_sierra = info.state.isin(SIERRA_STATES).to_numpy(dtype=np.float32)

    calendar, holidays = _known_calendar(panel, data_dir)
    oil_norm, oil_shock = _load_oil_series(panel, data_dir)

    # Store transactions (từ transactions.csv, ngoại suy giữ mức trung bình 14 ngày gần nhất cho vùng tương lai)
    log_tx_all, tx_val_all = _load_tx_matrix(panel, data_dir)
    tx_sub = log_tx_all[start : panel.cutoff]
    tx_v_sub = tx_val_all[start : panel.cutoff]
    tx_recent = (tx_sub[-14:] * tx_v_sub[-14:]).sum(axis=0) / np.maximum(1.0, tx_v_sub[-14:].sum(axis=0))
    tx_full = np.vstack([tx_sub, np.broadcast_to(tx_recent[None, :], (panel.horizon, nstore))]).astype("float32")
    # Chuẩn hóa theo từng cửa hàng
    tx_mean_s = (tx_sub * tx_v_sub).sum(axis=0) / np.maximum(1.0, tx_v_sub.sum(axis=0))
    tx_rel = (tx_full - tx_mean_s[None, :]).astype("float32")
    # Rolling 7d tx momentum (known up to cutoff, frozen in future)
    tx_roll7 = pd.DataFrame(tx_rel).rolling(7, min_periods=1).mean().to_numpy(dtype="float32", copy=True)
    tx_roll7[len(logs) :] = tx_roll7[len(logs) - 1]

    dates = pd.DatetimeIndex(panel.dates[start:end])
    theta = 2.0 * np.pi * dates.dayofyear.to_numpy() / 365.25
    day = dates.day.to_numpy()
    month_length = dates.days_in_month.to_numpy()
    semi_phase = np.where(day < 16, (day - 1) / 15.0, (day - 16) / np.maximum(month_length - 15.0, 1.0))

    doy = dates.dayofyear.to_numpy().astype(np.float32)
    bts_bell = np.exp(-0.5 * ((doy - 232.0) / 18.0) ** 2).astype(np.float32)
    bts_early = np.exp(-0.5 * ((doy - 210.0) / 12.0) ** 2).astype(np.float32)

    # 6 basis sóng mùa vụ năm riêng cho từng chuỗi (store, family)
    annual_basis = np.column_stack(
        [np.sin(theta), np.cos(theta), np.sin(2.0 * theta), np.cos(2.0 * theta), bts_bell, bts_early]
    ).astype("float32")

    cal_mat = np.column_stack(
        [
            calendar[start:end],
            *[f(k * theta) for k in (3, 4, 6, 9, 12) for f in (np.cos, np.sin)],
            *[f(k * 2.0 * np.pi * semi_phase) for k in (1, 2, 3) for f in (np.cos, np.sin)],
            oil_norm[start:end],
            oil_shock[start:end],
            bts_bell,
            bts_early,
        ]
    ).astype("float32")
    h = holidays[start:end]
    sierra_tx = np.stack(
        [
            np.outer(bts_bell, is_sierra),
            np.outer(bts_early, is_sierra),
            np.broadcast_to(is_sierra[None, :], (len(dates), nstore)),
            tx_roll7,
            (tx_full / 8.0),
        ],
        axis=-1,
    ).astype("float32")
    common = np.concatenate(
        (np.broadcast_to(cal_mat[:, None], (len(dates), nstore, cal_mat.shape[-1])), h, sierra_tx), axis=-1
    )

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
    # Khoảng cách ngoại suy sau nút cuối cùng (dương khi t > knots[-1], bằng 0 trước đó)
    extrap_frac = np.maximum(0.0, (np.arange(len(dates)) - knots[-1]) / float(spacing)).astype("float32")

    pos_init, occ_init = [], []
    days_idx = np.arange(train_days)
    pos_mask = (logs > 0) & keep
    for k in knots:
        span_k = np.exp(-np.abs(days_idx - k) / max(24.0, spacing * 1.5))[:, None, None]
        w_all = span_k * keep
        w_pos = span_k * pos_mask
        occ_rate = np.clip((w_pos.sum(0) + 0.3) / (w_all.sum(0) + 0.6), 0.02, 0.98)
        occ_init.append(np.log(occ_rate / (1.0 - occ_rate)))
        pos_init.append((logs * w_pos).sum(0) / np.maximum(w_pos.sum(0), 1e-4))

    valid_days, valid_stores = np.where(keep.any(axis=2))
    recency = np.exp(-0.0036 * (train_days - 1 - valid_days))
    weights = recency / recency.sum()

    def _t(a):
        return torch.as_tensor(np.ascontiguousarray(a).copy())

    arrays = dict(
        logs=_t(logs),
        valid=_t(keep.astype("float32")),
        promo=_t(prep.astype("float32")),
        common=_t(common.astype("float32")),
        annual=_t(annual_basis),
        dow=_t(dates.dayofweek.to_numpy(dtype="int64")),
        position=_t(positions.astype("float32")),
        extrap=_t(extrap_frac),
        kind=_t(kind.astype("int64")),
        state=_t(state.astype("int64")),
        cluster=_t(cluster.astype("int64")),
        pos_init=_t(np.stack(pos_init).astype("float32")),
        occ_init=_t(np.stack(occ_init).astype("float32")),
    )
    return arrays, valid_days, valid_stores, weights


class _HurdlePanelFactorV2Net(nn.Module):
    """HurdleFactorV2: Spline + Per-Series Annual Harmonics + Damped Trend Extrapolation + Hurdle."""

    def __init__(self, data: dict):
        super().__init__()
        self.data = data
        pos_init = data["pos_init"]
        occ_init = data["occ_init"]
        _, nstore, nfamily = pos_init.shape
        self.nfamily = nfamily
        n_ann = data["annual"].shape[-1]

        self.pos_level = nn.Parameter(pos_init.clone())
        self.occ_level = nn.Parameter(occ_init.clone())
        self.register_buffer("pos_init", pos_init.clone())
        self.register_buffer("occ_init", occ_init.clone())

        # Sóng mùa vụ năm riêng cho từng chuỗi (store, family) + chung theo family
        self.annual_sf = nn.Parameter(torch.zeros(nstore, nfamily, n_ann))
        self.annual_fam = nn.Parameter(torch.zeros(nfamily, n_ann))
        # Hệ số ngoại suy xu hướng mềm (giới hạn trong [0, 0.35] qua sigmoid)
        self.trend_logit = nn.Parameter(torch.full((nfamily,), -2.0))

        self.week_pos = nn.Parameter(torch.zeros(nstore, 7, nfamily))
        self.week_occ = nn.Parameter(torch.zeros(nstore, 7, nfamily))
        self.week_store = nn.Parameter(torch.zeros(nstore, 7))
        self.store = nn.Embedding(nstore, 12)
        self.kind = nn.Embedding(int(data["kind"].max()) + 1, 5)
        self.cluster = nn.Embedding(int(data["cluster"].max()) + 1, 6)
        self.state = nn.Embedding(int(data["state"].max()) + 1, 6)
        self.weekday = nn.Embedding(7, 5)

        self.loading = nn.Parameter(torch.zeros(nstore, nfamily, 5))
        self.family_loading = nn.Parameter(torch.zeros(nfamily, 5))
        self.store_network = _mlp(12 + 5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily * 2, 72, 5)
        self.family_pos_net = _mlp(5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily, 80, nfamily)
        self.family_occ_net = _mlp(5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily, 64, nfamily)
        self.family = nn.Embedding(nfamily, 10)
        self.promo_net = _mlp(10 + 6 + 5 + 1 + 2, 40, 2)
        self.promo_slopes = nn.Parameter(torch.zeros(nstore, nfamily, 3))
        self.family_promo = nn.Parameter(torch.zeros(nfamily, 3))
        self.register_buffer("families", torch.arange(nfamily))

    def forward(self, t, s):
        d = self.data
        pos = d["position"][t]
        idx = pos.long()
        frac = (pos - idx)[:, None]
        nxt = (idx + 1).clamp_max(len(self.pos_level) - 1)
        p_lvl = (1.0 - frac) * self.pos_level[idx, s] + frac * self.pos_level[nxt, s]
        o_lvl = (1.0 - frac) * self.occ_level[idx, s] + frac * self.occ_level[nxt, s]

        # Ngoại suy xu hướng có kẹp nhẹ khi vượt quá nút spline cuối cùng
        if len(self.pos_level) >= 2:
            slope = (self.pos_level[-1, s] - self.pos_level[-2, s]).clamp(-0.35, 0.35)
            damp = 0.35 * torch.sigmoid(self.trend_logit)[None, :]
            p_lvl = p_lvl + damp * slope * d["extrap"][t][:, None]

        # Sóng mùa vụ năm riêng cho từng (store, family)
        ann = d["annual"][t]  # (B, n_ann)
        ann_coeff = self.annual_sf[s] + self.annual_fam[None, :, :]  # (B, F, n_ann)
        ann_term = (ann_coeff * ann[:, None, :]).sum(-1)

        p = d["promo"][t, s]
        cal = d["common"][t, s]
        dow = d["dow"][t]
        loc = torch.cat(
            (self.kind(d["kind"][s]), self.state(d["state"][s]), self.cluster(d["cluster"][s]), self.weekday(dow), cal), -1
        )
        traffic = self.store_network(torch.cat((self.store(s), loc, p[:, :, 0], p[:, :, 0] - p[:, :, 2]), -1))
        load = self.loading[s] + self.family_loading
        traffic_term = traffic[:, 0, None] + (traffic[:, None, :] * load).sum(-1)

        fam_in = torch.cat((loc, p[:, :, 1]), -1)
        fam_pos = self.family_pos_net(fam_in)
        fam_occ = self.family_occ_net(fam_in)

        slopes = self.promo_slopes[s] + self.family_promo
        raw = p[:, :, 0]
        linear = (slopes * torch.stack((raw, (raw > 0).float(), raw - p[:, :, 2]), -1)).sum(-1)
        dow_vec = self.weekday(dow)[:, None, :].expand(-1, self.nfamily, -1)
        pfeat = torch.cat(
            (
                p,
                self.family(self.families).expand(len(t), -1, -1),
                dow_vec,
                p_lvl[:, :, None],
                (raw - p[:, :, 4])[:, :, None],
                (raw - p[:, :, 5])[:, :, None],
            ),
            -1,
        )
        local = self.promo_net(pfeat)
        pos_out = F.softplus(
            p_lvl + ann_term + self.week_pos[s, dow] + self.week_store[s, dow, None] + traffic_term + fam_pos + linear + local[:, :, 0]
        )
        occ_logit = o_lvl + self.week_occ[s, dow] + fam_occ + local[:, :, 1]
        return occ_logit, pos_out

    def penalty(self):
        dp = self.pos_level[1:] - self.pos_level[:-1]
        do = self.occ_level[1:] - self.occ_level[:-1]
        return (
            0.045 * (dp.square() + 0.0025).sqrt().mean()
            + 0.030 * (do.square() + 0.0025).sqrt().mean()
            + 0.009 * (self.pos_level - self.pos_init).square().mean()
            + 0.008 * (self.occ_level - self.occ_init).square().mean()
            + 0.075 * self.week_pos.square().mean()
            + 0.050 * self.week_occ.square().mean()
            + 0.070 * self.promo_slopes.square().mean()
            + 0.055 * self.loading.square().mean()
            + 0.045 * self.annual_sf.square().mean()
            + 0.012 * self.annual_fam.square().mean()
        )


def predict_neural_hfv2(
    panel: NeuralPanelData,
    data_dir: str | Path,
    span: int = 760,
    spacing: int = 24,
    use_huber: bool = False,
    steps: int = 3100,
    seed: int = 4111,
    threads: int = 4,
) -> np.ndarray:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, t, s, weight = _prepare_hfv2_data(panel, Path(data_dir), span=span, spacing=spacing)
    mod = _HurdlePanelFactorV2Net(data)
    specific = (
        mod.pos_level,
        mod.occ_level,
        mod.annual_sf,
        mod.annual_fam,
        mod.trend_logit,
        mod.week_pos,
        mod.week_occ,
        mod.week_store,
        mod.loading,
        mod.promo_slopes,
        mod.family_loading,
        mod.family_promo,
    )
    ids = set(map(id, specific))
    optim = torch.optim.AdamW(
        [
            {"params": list(specific), "lr": 0.022, "weight_decay": 0.0002},
            {"params": [p for p in mod.parameters() if id(p) not in ids], "lr": 0.0018, "weight_decay": 0.007},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=steps, eta_min=0.0002)

    ema_start = int(steps * 0.80)
    ema_state = None
    for step, inds in enumerate(rng.choice(len(t), size=(steps, 128), p=weight)):
        tday = torch.as_tensor(t[inds])
        store = torch.as_tensor(s[inds])
        occ_logit, pos = mod(tday, store)
        yy = data["logs"][tday, store]
        vv = data["valid"][tday, store]
        inc = (yy > 0).float()
        pred = torch.sigmoid(occ_logit) * pos
        if use_huber:
            err = 0.85 * (pred - yy).square() + 0.15 * F.smooth_l1_loss(pred, yy, reduction="none", beta=0.6)
        else:
            err = (pred - yy).square()
        fit_loss = (err * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(occ_logit, inc, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        pos_m = inc * vv
        sale_loss = ((pos - yy).square() * pos_m).sum() / pos_m.sum().clamp_min(1)
        loss = fit_loss + 0.20 * occ_loss + 0.12 * sale_loss + mod.penalty()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), 4.0)
        optim.step()
        sched.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}
                else:
                    for k, v in mod.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(0.99).add_(v.detach(), alpha=0.01)

    if ema_state is not None:
        mod.load_state_dict(ema_state)
    mod.eval()
    days = len(data["logs"])
    stores = panel.n_stores
    t_fut = np.repeat(np.arange(days, days + panel.horizon), stores)
    s_fut = np.tile(np.arange(stores), panel.horizon)
    preds = []
    with torch.inference_mode():
        for j in range(0, len(t_fut), 128):
            occ, pos = mod(torch.as_tensor(t_fut[j : j + 128]), torch.as_tensor(s_fut[j : j + 128]))
            preds.append(torch.sigmoid(occ) * pos)
    return np.expm1(torch.cat(preds).clamp(0.0, 18.0).numpy()).reshape(panel.horizon, -1)


# =============================================================================
# 3. Worker song song & Pipeline v16
# =============================================================================


def _v16_worker(
    kind: str,
    seed: int,
    npanel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    cp: Path,
    threads: int,
) -> tuple[str, int, float, float]:
    t0 = time.perf_counter()
    if kind == "HFV2_Long":
        raw = predict_neural_hfv2(npanel, data_dir, span=1150, spacing=32, use_huber=False, seed=seed, threads=threads)
    elif kind == "HFV2_Short":
        raw = predict_neural_hfv2(npanel, data_dir, span=450, spacing=14, use_huber=False, seed=seed, threads=threads)
    else:
        raw = predict_neural_hfv2(npanel, data_dir, span=760, spacing=24, use_huber=True, seed=seed, threads=threads)
    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
    return kind, seed, dt, sc


def run_v16_cutoff(
    spec: dict,
    data_dir: Path,
    caches: dict[str, Path],
    threads: int,
    workers: int,
    force: bool,
    new_branches_to_run: list[str] | None = None,
) -> dict[str, np.ndarray]:
    tag = spec["tag"]
    tr_df = spec["train_df"]
    fu_df = spec["future_df"]
    c9, c10, c11, c12, c13, c14, c15, c16 = (
        caches["v9"],
        caches["v10"],
        caches["v11"],
        caches["v12"],
        caches["v13"],
        caches["v14"],
        caches["v15"],
        caches["v16"],
    )
    p_open = np.clip(np.load(c9 / f"{tag}_p_open.npy"), 0.0, 1.0)
    preds: dict[str, np.ndarray] = {}

    # Nạp 15 nhánh v15 từ cache
    for b, sds in [
        ("Neural_Hurdle", [1411, 2411]),
        ("Neural_HurdleMatched", [1411, 2411]),
        ("Neural_Factor", [1161, 2161]),
        ("Neural_Graph", [1721]),
    ]:
        preds[f"{b}_MS{len(sds)+1}"] = np.mean(
            [np.load(c9 / f"{tag}_{b}.npy")] + [np.load(c12 / f"{tag}_{b}_s{sd}.npy") for sd in sds], axis=0
        )
    preds["ByFam_Unscaled_LGBM"] = np.load(c9 / f"{tag}_ByFam_Unscaled_LGBM.npy")
    preds["ByFam_Scaled_XGB"] = np.load(c10 / f"{tag}_ByFam_Scaled_XGB.npy")
    preds["ByFam_Scaled_LGBM_4Y"] = np.load(c10 / f"{tag}_ByFam_Scaled_LGBM_4Y.npy")
    preds["Global_Direct_LGBM"] = np.load(c11 / f"{tag}_Global_Direct_LGBM.npy")
    preds["ByFam_Direct_LGBM"] = np.load(c11 / f"{tag}_ByFam_Direct_LGBM.npy")
    preds["Neural_CrossFamilyHurdle_MS3"] = np.mean(
        [np.load(c13 / f"{tag}_Neural_CrossFamilyHurdle_s{sd}.npy") for sd in [311, 1311, 2311]], axis=0
    )
    preds["Neural_StoreDecomp_MS3"] = np.mean(
        [np.load(c13 / f"{tag}_Neural_StoreDecomp_s{sd}.npy") for sd in [611, 1611, 2611]], axis=0
    )
    preds["ByFam_Direct_Hurdle_LGBM"] = np.load(c13 / f"{tag}_ByFam_Direct_Hurdle_LGBM.npy")
    preds["Neural_Seq2Horizon_MS3"] = np.mean(
        [np.load(c14 / f"{tag}_Neural_Seq2Horizon_s{sd}.npy") for sd in [911, 1911, 2911]], axis=0
    )
    preds["Neural_TxOilCrossFam_MS3"] = np.mean(
        [np.load(c14 / f"{tag}_Neural_TxOilCrossFam_s{sd}.npy") for sd in [421, 1421, 2421]], axis=0
    )
    preds["Neural_HurdleFactor_MS3"] = np.mean(
        [np.load(c15 / f"{tag}_Neural_HurdleFactor_s{sd}.npy") for sd in [1611, 2611, 3611]], axis=0
    )

    target_new = set(
        new_branches_to_run
        if new_branches_to_run is not None
        else ["Neural_HFV2_Long_MS3", "Neural_HFV2_Short_MS3", "Neural_HFV2_TxHuber_MS3"]
    )
    print(f"\n==================== V16 CUTOFF [{tag.upper()}] ====================", flush=True)

    jobs = []
    for bname, kind, seeds in [
        ("Neural_HFV2_Long_MS3", "HFV2_Long", LONG_SEEDS),
        ("Neural_HFV2_Short_MS3", "HFV2_Short", SHORT_SEEDS),
        ("Neural_HFV2_TxHuber_MS3", "HFV2_TxHuber", TXHUB_SEEDS),
    ]:
        if bname in target_new:
            for sd in seeds:
                cp = c16 / f"{tag}_Neural_{kind}_s{sd}.npy"
                if force or not cp.exists():
                    jobs.append((kind, sd, cp))

    if jobs:
        npanel_raw, _ = build_neural_panel(tr_df, fu_df, repair_promo=False)
        npanel, recs = repair_panel_with_schedule_predictor(npanel_raw)
        if recs:
            print(f"  [SchedulePredictor] Đã sửa: {recs}", flush=True)
        n_workers = max(1, min(workers, len(jobs)))
        print(f"  [Parallel] Chạy {len(jobs)} seed bằng {n_workers} workers x {threads} threads...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_v16_worker, k, sd, npanel, data_dir, fu_df, p_open, cp, threads) for k, sd, cp in jobs]
            for fut in as_completed(futs):
                k, sd, dt, sc = fut.result()
                msg = f"  [{k:16s} s={sd:4d}] {dt:6.1f}s"
                if np.isfinite(sc):
                    msg += f" | RMSLE={sc:.5f}"
                print(msg, flush=True)
        del npanel, npanel_raw
        gc.collect()

    for bname, kind, seeds in [
        ("Neural_HFV2_Long_MS3", "HFV2_Long", LONG_SEEDS),
        ("Neural_HFV2_Short_MS3", "HFV2_Short", SHORT_SEEDS),
        ("Neural_HFV2_TxHuber_MS3", "HFV2_TxHuber", TXHUB_SEEDS),
    ]:
        if bname in target_new:
            preds[bname] = np.mean([np.load(c16 / f"{tag}_Neural_{kind}_s{sd}.npy") for sd in seeds], axis=0)
            if "sales" in fu_df.columns:
                print(f"  => {bname:28s} | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds[bname])):.5f}", flush=True)

    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint v16 Fast: Multi-Scale HurdleFactorV2 + SchedulePredictor.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v16_hfv2_sched.csv"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--l2", type=float, default=0.03)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 17)}
    t_start = time.perf_counter()
    cutoffs = build_cutoffs(args.data_dir)
    all_preds: dict[str, dict[str, np.ndarray]] = {}
    all_dfs: dict[str, pd.DataFrame] = {}

    for spec in cutoffs[:3]:
        tag = spec["tag"]
        all_preds[tag] = run_v16_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            caches=caches,
            threads=args.threads,
            workers=args.workers,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    new_all = ["Neural_HFV2_Long_MS3", "Neural_HFV2_Short_MS3", "Neural_HFV2_TxHuber_MS3"]
    candidates = [
        ("v15 baseline (15)", V15_BASE_BRANCHES),
        ("+ HFV2_Long (16)", V15_BASE_BRANCHES + ["Neural_HFV2_Long_MS3"]),
        ("+ HFV2_Short (16)", V15_BASE_BRANCHES + ["Neural_HFV2_Short_MS3"]),
        ("+ HFV2_TxHuber (16)", V15_BASE_BRANCHES + ["Neural_HFV2_TxHuber_MS3"]),
        ("+ Long + Short (17)", V15_BASE_BRANCHES + ["Neural_HFV2_Long_MS3", "Neural_HFV2_Short_MS3"]),
        ("+ Long + TxHuber (17)", V15_BASE_BRANCHES + ["Neural_HFV2_Long_MS3", "Neural_HFV2_TxHuber_MS3"]),
        ("+ Short + TxHuber (17)", V15_BASE_BRANCHES + ["Neural_HFV2_Short_MS3", "Neural_HFV2_TxHuber_MS3"]),
        ("v16 All 3 new (18)", V15_BASE_BRANCHES + new_all),
    ]

    print("\n================ ĐỐI CHIẾU OOS V16 (VAL2 & TEST) ================")
    rows = []
    for label, bset in candidates:
        s2, _, _, _ = fit_eval_robust(
            bset, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], l2_g=args.l2, l2_f=args.l2
        )
        st, _, wg, _ = fit_eval_robust(
            bset,
            [all_preds["val1"], all_preds["val2"]],
            [all_dfs["val1"], all_dfs["val2"]],
            all_preds["test"],
            all_dfs["test"],
            l2_g=args.l2,
            l2_f=args.l2,
        )
        m = 0.5 * (s2 + st)
        rows.append((m, st, label, bset, s2, wg))
        print(f"  {label:30s} | OOS VAL2={s2:.5f} | OOS TEST={st:.5f} | Mean={m:.5f}", flush=True)

    best_mean, best_te, best_label, best_branches, best_v2, _ = min(rows, key=lambda x: x[0])
    print(f"\n>>> WINNER V16: {best_label} | Mean OOS={best_mean:.5f} (VAL2={best_v2:.5f}, TEST={best_te:.5f})")

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.")
        return

    kag_spec = cutoffs[3]
    winner_new = [b for b in best_branches if b in new_all]
    all_preds["kag"] = run_v16_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        caches=caches,
        threads=args.threads,
        workers=args.workers,
        force=args.force,
        new_branches_to_run=winner_new,
    )
    all_dfs["kag"] = kag_spec["future_df"]

    _, pred_kag, wg_kag, wf_kag = fit_eval_robust(
        best_branches,
        [all_preds["val1"], all_preds["val2"], all_preds["test"]],
        [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
        all_preds["kag"],
        all_dfs["kag"],
        l2_g=args.l2,
        l2_f=args.l2,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({"id": all_dfs["kag"]["id"].to_numpy(), "sales": pred_kag})
    assert len(sub_df) == len(all_dfs["kag"]) and int(sub_df["sales"].isna().sum()) == 0
    sub_df.to_csv(args.out, index=False)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"Trọng số toàn cục cuối (32 ngành): {dict(zip(best_branches, np.round(wg_kag, 4)))}")
    print(f"Trọng số SCHOOL: {dict(zip(best_branches, np.round(wf_kag['SCHOOL AND OFFICE SUPPLIES'], 4)))}")
    print(f"Đã lưu submission: {args.out} ({len(sub_df):,} rows, mean={sub_df['sales'].mean():.2f})")
    print(f"Tổng thời gian chạy: {elapsed_min:.2f} phút")

    summary = {
        "winner": best_label,
        "branches": best_branches,
        "val2_oos_rmsle": round(float(best_v2), 5),
        "test_oos_rmsle": round(float(best_te), 5),
        "mean_oos_rmsle": round(float(best_mean), 5),
        "global_weights_excl_school": {k: round(float(v), 5) for k, v in zip(best_branches, wg_kag)},
        "school_weights": {k: round(float(v), 5) for k, v in zip(best_branches, wf_kag["SCHOOL AND OFFICE SUPPLIES"])},
        "elapsed_minutes": round(elapsed_min, 2),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

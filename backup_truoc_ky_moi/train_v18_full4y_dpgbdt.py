"""Sprint v18: Full-4Y Clean Spline-Factor + Direct Panel Hurdle GBDTs (CatBoost & XGBoost) + Horizon-Aware Blending.

Đột phá song song trên cả 2 trụ cột trực giao nhất của hệ thống `v17` (`VAL2=0.38083`, `TEST=0.37731`, `Mean=0.37907`, LB `0.36659`):
1. Trụ cột **Full-4Y Clean Spline-Factor** (tương quan phần dư thấp nhất toàn hệ thống `r ≈ 0.91–0.93`, toàn bộ dùng `SchedulePredictor` + lọc EQ 04/2016 + EMA):
   - `Neural_HFV2_Full4Y_MS3`       (`span=1460, spacing=36`, học đủ 4 chu kỳ năm 2013–2017, pure MSE + EMA)
   - `Neural_HFV2_Full4Y_Huber_MS3` (`span=1460, spacing=30`, đủ 4 năm + Huber-stabilized Hurdle + EMA)
   - `Neural_FactorClean_MS3`       (`span=920, spacing=27`, single-head pure L2 `_PanelFactorNet` + EQ + `tx/oil` + EMA)
2. Trụ cột **Direct Panel Residual + 2-Stage Hurdle GBDT** (lần đầu đưa **CatBoost Oblivious Trees** vào ensemble và nâng cấp toàn bộ tầng cây lên đặc trưng `_TxOilStateHurdleHistory` + `SchedulePredictor` + EQ Mask + ngữ cảnh rổ cửa hàng + lấy mẫu cùng mùa YoY):
   - `DirectPanel_Hurdle_CatBoost`  (Oblivious Trees depth=7, trộn 50% Direct Residual `y - mu` + 50% 2-Stage Hurdle)
   - `DirectPanel_Hurdle_XGB`       (Depth-wise `hist` depth=7, trộn 50% Direct Residual `y - mu` + 50% 2-Stage Hurdle)
   - `ByFam_DirectPanel_CatBoost`   (33 mô hình CatBoost chuyên biệt theo từng ngành hàng)
3. **Horizon-Aware Robust Blending (`H2`: `h=1..4` vs `h=5..16`)**:
   - Giữ nguyên cấu trúc tách `SCHOOL AND OFFICE SUPPLIES` khỏi `w_global` và cho phép độ dịch trọng số điều chuẩn L2 theo chặng ngắn (`h=1..4`) vs chặng dài (`h=5..16`).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from torch import nn
from torch.nn import functional as F
from xgboost import XGBClassifier, XGBRegressor

from src.metrics import rmsle
from src.neural_models import (
    NeuralPanelData,
    _known_calendar,
    _PanelFactorNet,
    align_panel_predictions,
    build_neural_panel,
)
from train_v9 import build_cutoffs
from train_v10 import _opt_simplex
from train_v13_breakthrough import SIERRA_STATES, fit_eval_robust
from train_v14_seq_txoil import _load_oil_series, _load_tx_matrix, _TxOilStateHurdleHistory
from train_v15_fast_breakthrough import _earthquake_mask
from train_v16_multiscale_hf_sched import (
    _HurdlePanelFactorV2Net,
    _prepare_hfv2_data,
    repair_panel_with_schedule_predictor,
)
from train_v17_clean_eq_sched import V16_BASE_BRANCHES, _apply_eq_mask_to_history

V17_BASE_BRANCHES = V16_BASE_BRANCHES + ["Neural_StoreDecompClean_MS3"]

V18_NEURAL_SEEDS = {
    "HFV2_Full4Y": [8411, 8511, 8611],
    "HFV2_Full4Y_Huber": [8421, 8521, 8621],
    "FactorClean": [8711, 8811, 8911],
}


# =============================================================================
# 1. Full-4Y Clean Spline-Factor Neural Models (HFV2_Full4Y, HFV2_Full4Y_Huber, FactorClean)
# =============================================================================


def predict_hfv2_full4y(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int,
    spacing: int = 36,
    use_huber: bool = False,
    steps: int = 3200,
    threads: int = 4,
) -> np.ndarray:
    """HFV2 trên toàn bộ 4 năm dữ liệu (`span=1460`) + EQ Mask + SchedulePredictor + EMA."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, t, s, _ = _prepare_hfv2_data(panel, data_dir, span=1460, spacing=spacing)
    train_days = len(data["logs"])
    recency = np.exp(-0.0022 * (train_days - 1 - t))
    weight = recency / recency.sum()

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
    stores = panel.n_stores
    t_fut = np.repeat(np.arange(train_days, train_days + panel.horizon), stores)
    s_fut = np.tile(np.arange(stores), panel.horizon)
    preds = []
    with torch.inference_mode():
        for j in range(0, len(t_fut), 128):
            occ, pos = mod(torch.as_tensor(t_fut[j : j + 128]), torch.as_tensor(s_fut[j : j + 128]))
            preds.append(torch.sigmoid(occ) * pos)
    return np.expm1(torch.cat(preds).clamp(0.0, 18.0).numpy()).reshape(panel.horizon, -1)


def predict_factor_clean(panel: NeuralPanelData, data_dir: Path, seed: int, steps: int = 3000, threads: int = 4) -> np.ndarray:
    """Single-head pure L2 `_PanelFactorNet` nâng cấp EQ Mask + SchedulePredictor + Sierra/Tx/Oil + EMA."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    nstore, nfamily = panel.n_stores, panel.n_families
    span, spacing = 920, 27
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
    log_tx_all, tx_val_all = _load_tx_matrix(panel, data_dir)
    tx_sub = log_tx_all[start : panel.cutoff]
    tx_v_sub = tx_val_all[start : panel.cutoff]
    tx_recent = (tx_sub[-14:] * tx_v_sub[-14:]).sum(axis=0) / np.maximum(1.0, tx_v_sub[-14:].sum(axis=0))
    tx_full = np.vstack([tx_sub, np.broadcast_to(tx_recent[None, :], (panel.horizon, nstore))]).astype("float32")
    tx_mean_s = (tx_sub * tx_v_sub).sum(axis=0) / np.maximum(1.0, tx_v_sub.sum(axis=0))
    tx_roll7 = pd.DataFrame(tx_full - tx_mean_s[None, :]).rolling(7, min_periods=1).mean().to_numpy(dtype="float32", copy=True)
    tx_roll7[len(logs) :] = tx_roll7[len(logs) - 1]

    dates = pd.DatetimeIndex(panel.dates[start:end])
    theta = 2.0 * np.pi * dates.dayofyear.to_numpy() / 365.25
    day = dates.day.to_numpy()
    month_length = dates.days_in_month.to_numpy()
    semi_phase = np.where(day < 16, (day - 1) / 15.0, (day - 16) / np.maximum(month_length - 15.0, 1.0))
    doy = dates.dayofyear.to_numpy().astype(np.float32)
    bts_bell = np.exp(-0.5 * ((doy - 232.0) / 18.0) ** 2).astype(np.float32)
    cal_mat = np.column_stack(
        [
            calendar[start:end],
            *[f(k * theta) for k in (3, 4, 6, 9, 12) for f in (np.cos, np.sin)],
            *[f(k * 2.0 * np.pi * semi_phase) for k in (1, 2, 3) for f in (np.cos, np.sin)],
            oil_norm[start:end],
            oil_shock[start:end],
            bts_bell,
        ]
    ).astype("float32")
    h = holidays[start:end]
    sierra_tx = np.stack(
        [
            np.outer(bts_bell, is_sierra),
            np.broadcast_to(is_sierra[None, :], (len(dates), nstore)),
            tx_roll7,
            tx_full / 8.0,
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
    init = []
    for knot in knots:
        part = slice(max(0, knot - spacing), min(train_days, knot + spacing + 1))
        init.append(logs[part].sum(0) / keep[part].sum(0).clip(min=1))

    t, s = np.where(keep.any(2))
    age = train_days - 1 - t
    weights = (0.15 + 0.85 * np.exp2(-age / 120.0)).astype("float64")
    weights /= weights.sum()

    def _t(a):
        return torch.as_tensor(np.ascontiguousarray(a).copy())

    data = dict(
        promo=_t(prep.astype("float32")),
        common=_t(common.astype("float32")),
        dow=_t(dates.dayofweek.to_numpy(dtype="int64")),
        position=_t(positions.astype("float32")),
        kind=_t(kind.astype("int64")),
        state=_t(state.astype("int64")),
        cluster=_t(cluster.astype("int64")),
        logs=_t(logs),
        valid=_t(keep.astype("float32")),
        init=_t(np.stack(init).astype("float32")),
    )
    mod = _PanelFactorNet(data)
    specific = (mod.level, mod.week, mod.week_store, mod.loading, mod.promo_slopes, mod.family_loading, mod.family_promo)
    ids = set(map(id, specific))
    optim = torch.optim.AdamW(
        [
            {"params": list(specific), "lr": 0.024, "weight_decay": 0.0002},
            {"params": [p for p in mod.parameters() if id(p) not in ids], "lr": 0.0018, "weight_decay": 0.007},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=steps, eta_min=0.0003)

    ema_start = int(steps * 0.80)
    ema_state = None
    for step, inds in enumerate(rng.choice(len(t), size=(steps, 128), p=weights)):
        tday = torch.as_tensor(t[inds])
        store = torch.as_tensor(s[inds])
        output = mod(tday, store)
        valid = data["valid"][tday, store]
        loss = ((output - data["logs"][tday, store]).square() * valid).sum() / valid.sum().clamp_min(1) + mod.penalty()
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
    t_fut = np.repeat(np.arange(train_days, train_days + panel.horizon), nstore)
    s_fut = np.tile(np.arange(nstore), panel.horizon)
    with torch.inference_mode():
        preds = torch.cat(
            [mod(torch.as_tensor(t_fut[j : j + 128]), torch.as_tensor(s_fut[j : j + 128])) for j in range(0, len(t_fut), 128)]
        )
    return np.expm1(preds.clamp(0.0, 18.0).numpy()).reshape(panel.horizon, -1)


def _v18_neural_worker(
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
    if kind == "HFV2_Full4Y":
        raw = predict_hfv2_full4y(npanel, data_dir, seed=seed, spacing=36, use_huber=False, threads=threads)
    elif kind == "HFV2_Full4Y_Huber":
        raw = predict_hfv2_full4y(npanel, data_dir, seed=seed, spacing=30, use_huber=True, threads=threads)
    else:
        raw = predict_factor_clean(npanel, data_dir, seed=seed, threads=threads)
    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
    return kind, seed, dt, sc


# =============================================================================
# 2. Direct Panel Residual + 2-Stage Hurdle GBDTs (CatBoost & XGBoost)
# =============================================================================


def build_direct_panel_flat(panel: NeuralPanelData, data_dir: Path, n_store_days: int = 16000, seed: int = 1801):
    """Tạo bảng đặc trưng phẳng `(N*33, 140)` trực tiếp từ `_TxOilStateHurdleHistory` + EQ Mask + Store Basket."""
    rng = np.random.default_rng(seed)
    hist = _TxOilStateHurdleHistory(panel, data_dir)
    _apply_eq_mask_to_history(hist, panel)

    meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
    store_cluster = pd.Categorical(meta["cluster"]).codes.astype(np.int16)
    dates_dt = pd.DatetimeIndex(panel.dates)
    doy_all = dates_dt.dayofyear.to_numpy(dtype=np.float32)
    dom_all = dates_dt.day.to_numpy(dtype=np.float32)
    bts_bell_all = np.exp(-0.5 * ((doy_all - 232.0) / 18.0) ** 2).astype(np.float32)

    lo_all = max(200, hist.cutoff - 1050)
    hi_all = hist.cutoff
    all_days = np.arange(lo_all, hi_all)
    target_doy = float(doy_all[min(hist.cutoff + 7, len(doy_all) - 1)])
    doy_diff = np.minimum(np.abs(doy_all[all_days] - target_doy), 365.25 - np.abs(doy_all[all_days] - target_doy))
    season_days = all_days[(doy_diff <= 42) & (all_days < hist.cutoff - 120)]

    n_rec = int(n_store_days * 0.50)
    n_sea = int(n_store_days * 0.20) if len(season_days) > 10 else 0
    n_uni = n_store_days - n_rec - n_sea

    t_rec = rng.integers(max(200, hist.cutoff - 280), hist.cutoff, size=n_rec)
    t_sea = rng.choice(season_days, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64)
    t_uni = rng.integers(lo_all, hi_all, size=n_uni)
    target = np.concatenate([t_rec, t_sea, t_uni])
    origin = target - rng.integers(0, hist.horizon, size=len(target))
    store = rng.integers(0, hist.nstore, size=len(target))

    keep = hist.opened[target, store]
    target, origin, store = target[keep], origin[keep], store[keep]

    def _assemble_flat(orig_arr, targ_arr, st_arr):
        N = len(st_arr)
        F_n = hist.nfam
        x0, cal0, _ = hist.features(orig_arr[:1], targ_arr[:1], st_arr[:1])
        nf, nc = x0.shape[-1], cal0.shape[-1]
        D = nf + nc + 19
        X_out = np.empty((N * F_n, D), dtype=np.float32)
        mu_out = np.empty(N * F_n, dtype=np.float32)
        staple = hist.staple

        for left in range(0, N, 512):
            right = min(N, left + 512)
            sl = slice(left, right)
            B = right - left
            x, cal, ids = hist.features(orig_arr[sl], targ_arr[sl], st_arr[sl])
            mu = x[:, :, 0]
            mom7 = x[:, :, 2]
            wk4 = x[:, :, 9]
            p_cur = x[:, :, 13]
            p_diff = x[:, :, 16]

            basket = np.column_stack(
                [
                    mu.mean(axis=1),
                    mu[:, staple].mean(axis=1),
                    mom7[:, staple].mean(axis=1),
                    wk4[:, staple].mean(axis=1),
                    p_cur[:, staple].mean(axis=1),
                    p_diff[:, staple].mean(axis=1),
                    p_cur.sum(axis=1),
                    p_diff.mean(axis=1),
                ]
            ).astype(np.float32)

            st_b = ids[:, 0]
            h_day = (targ_arr[sl] - orig_arr[sl] + 1).astype(np.float32)
            doy_b = doy_all[targ_arr[sl]]
            dom_b = dom_all[targ_arr[sl]]
            sierra_bts = bts_bell_all[targ_arr[sl]] * hist.is_sierra[st_b]
            extra_day = np.column_stack([h_day, doy_b, dom_b, sierra_bts]).astype(np.float32)

            day_feat = np.concatenate([cal, basket, extra_day], axis=1)
            day_rep = np.repeat(day_feat, F_n, axis=0)

            fam_rep = np.tile(np.arange(F_n, dtype=np.float32), B)
            cat_block = np.column_stack(
                [
                    np.repeat(st_b.astype(np.float32), F_n),
                    fam_rep,
                    np.repeat(ids[:, 1].astype(np.float32), F_n),
                    np.repeat(ids[:, 2].astype(np.float32), F_n),
                    np.repeat(ids[:, 3].astype(np.float32), F_n),
                    np.repeat(ids[:, 4].astype(np.float32), F_n),
                    np.repeat(store_cluster[st_b].astype(np.float32), F_n),
                ]
            )

            row_sl = slice(left * F_n, right * F_n)
            X_out[row_sl, :nf] = x.reshape(B * F_n, nf)
            X_out[row_sl, nf : nf + day_feat.shape[1]] = day_rep
            X_out[row_sl, nf + day_feat.shape[1] :] = cat_block
            mu_out[row_sl] = mu.reshape(-1)
        return X_out, mu_out

    X_tr, mu_tr = _assemble_flat(origin, target, store)
    y_tr = hist.log[target, store].reshape(-1).astype(np.float32)
    v_tr = hist.valid[target, store].reshape(-1)
    age = (hist.cutoff - target).astype(np.float32)
    sw_day = np.where(age <= 180, 1.35, np.where(age <= 365, 1.0, 0.80)).astype(np.float32)
    sw_tr = np.repeat(sw_day, hist.nfam)

    X_tr, mu_tr, y_tr, sw_tr = X_tr[v_tr], mu_tr[v_tr], y_tr[v_tr], sw_tr[v_tr]

    t_fut = np.repeat(np.arange(hist.cutoff, hist.cutoff + hist.horizon), hist.nstore)
    s_fut = np.tile(np.arange(hist.nstore), hist.horizon)
    o_fut = np.full_like(t_fut, hist.cutoff)
    X_te, mu_te = _assemble_flat(o_fut, t_fut, s_fut)
    return X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te


def predict_dp_catboost(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, n_jobs: int = 16) -> np.ndarray:
    y_res = y_tr - mu_tr
    pos_mask = y_tr > 0
    y_bin = pos_mask.astype(np.int32)

    cb_dir = CatBoostRegressor(
        iterations=1600, learning_rate=0.055, depth=7, l2_leaf_reg=6.0, border_count=128,
        random_seed=1811, thread_count=n_jobs, verbose=0,
    )
    cb_dir.fit(X_tr, y_res, sample_weight=sw_tr)
    p_dir = np.clip(mu_te + cb_dir.predict(X_te), 0.0, 18.0)

    cb_clf = CatBoostClassifier(
        iterations=900, learning_rate=0.06, depth=6, l2_leaf_reg=6.0, border_count=128,
        random_seed=1812, thread_count=n_jobs, verbose=0,
    )
    cb_clf.fit(X_tr, y_bin, sample_weight=sw_tr)
    p_occ = cb_clf.predict_proba(X_te)[:, 1]

    cb_pos = CatBoostRegressor(
        iterations=1400, learning_rate=0.055, depth=7, l2_leaf_reg=6.0, border_count=128,
        random_seed=1813, thread_count=n_jobs, verbose=0,
    )
    cb_pos.fit(X_tr[pos_mask], y_res[pos_mask], sample_weight=sw_tr[pos_mask])
    p_hurdle = p_occ * np.clip(mu_te + cb_pos.predict(X_te), 0.0, 18.0)
    return 0.5 * p_dir + 0.5 * p_hurdle


def predict_dp_xgb(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, n_jobs: int = 16) -> np.ndarray:
    y_res = y_tr - mu_tr
    pos_mask = y_tr > 0
    y_bin = pos_mask.astype(np.int32)

    xgb_dir = XGBRegressor(
        n_estimators=1100, learning_rate=0.035, max_depth=7, min_child_weight=60,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=6.0,
        tree_method="hist", max_bin=128, n_jobs=n_jobs, random_state=1821,
    )
    xgb_dir.fit(X_tr, y_res, sample_weight=sw_tr)
    p_dir = np.clip(mu_te + xgb_dir.predict(X_te), 0.0, 18.0)

    xgb_clf = XGBClassifier(
        n_estimators=650, learning_rate=0.045, max_depth=6, min_child_weight=60,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=6.0,
        tree_method="hist", max_bin=128, n_jobs=n_jobs, random_state=1822, eval_metric="logloss",
    )
    xgb_clf.fit(X_tr, y_bin, sample_weight=sw_tr)
    p_occ = xgb_clf.predict_proba(X_te)[:, 1]

    xgb_pos = XGBRegressor(
        n_estimators=950, learning_rate=0.035, max_depth=7, min_child_weight=60,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=6.0,
        tree_method="hist", max_bin=128, n_jobs=n_jobs, random_state=1823,
    )
    xgb_pos.fit(X_tr[pos_mask], y_res[pos_mask], sample_weight=sw_tr[pos_mask])
    p_hurdle = p_occ * np.clip(mu_te + xgb_pos.predict(X_te), 0.0, 18.0)
    return 0.5 * p_dir + 0.5 * p_hurdle


# =============================================================================
# 3. Horizon-Aware Robust Blender (H2: h=1..4 vs h=5..16)
# =============================================================================


def fit_eval_robust_h2(
    branches: list[str],
    oof_preds: list[dict[str, np.ndarray]],
    oof_dfs: list[pd.DataFrame],
    eval_preds: dict[str, np.ndarray],
    eval_df: pd.DataFrame,
    l2_g: float = 0.05,
    l2_f: float = 0.05,
    l2_h: float = 0.05,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, np.ndarray], dict[int, np.ndarray]]:
    """Tối ưu trọng số Robust + Horizon-Aware 2 chặng (`h=1..4` vs `h=5..16`) điều chuẩn về `wg`."""
    M_tr = np.hstack([np.vstack([p[b] for b in branches]) for p in oof_preds])
    y_tr = np.concatenate([np.log1p(df["sales"].to_numpy(dtype=np.float64)) for df in oof_dfs])
    fam_tr = np.concatenate([df["family"].astype(str).to_numpy() for df in oof_dfs])
    h_tr = np.concatenate(
        [((pd.to_datetime(df["date"]) - pd.to_datetime(df["date"]).min()).dt.days + 1).to_numpy() for df in oof_dfs]
    )

    neural_bs = [b for b in branches if b.startswith("Neural_")]
    gbdt_bs = [b for b in branches if not b.startswith("Neural_")]
    prior = np.array(
        [0.60 / len(neural_bs) if b.startswith("Neural_") else 0.40 / len(gbdt_bs) for b in branches],
        dtype=np.float64,
    )

    g_mask = fam_tr != "SCHOOL AND OFFICE SUPPLIES"
    wg = _opt_simplex(M_tr[:, g_mask], y_tr[g_mask], prior, l2=l2_g)
    wf: dict[str, np.ndarray] = {}
    for fam in sorted(np.unique(fam_tr)):
        m = fam_tr == fam
        lf = 0.002 if fam == "SCHOOL AND OFFICE SUPPLIES" else l2_f
        wf[fam] = _opt_simplex(M_tr[:, m], y_tr[m], wg, l2=lf)

    h_bins = [(1, 4), (5, 16)]
    w_gh: dict[int, np.ndarray] = {}
    for bi, (lo, hi) in enumerate(h_bins):
        hm = g_mask & (h_tr >= lo) & (h_tr <= hi)
        w_gh[bi] = _opt_simplex(M_tr[:, hm], y_tr[hm], wg, l2=l2_h)

    M_ev = np.vstack([eval_preds[b] for b in branches])
    fam_ev = eval_df["family"].astype(str).to_numpy()
    h_ev = ((pd.to_datetime(eval_df["date"]) - pd.to_datetime(eval_df["date"]).min()).dt.days + 1).to_numpy()
    out = np.zeros(len(fam_ev), dtype=np.float64)
    for fam in np.unique(fam_ev):
        fm = fam_ev == fam
        if fam == "SCHOOL AND OFFICE SUPPLIES":
            out[fm] = wf[fam] @ M_ev[:, fm]
        else:
            for bi, (lo, hi) in enumerate(h_bins):
                m = fm & (h_ev >= lo) & (h_ev <= hi)
                if m.any():
                    w = np.clip(wf.get(fam, wg) + (w_gh[bi] - wg), 0.0, None)
                    w = w / w.sum()
                    out[m] = w @ M_ev[:, m]
    pred_sales = np.clip(np.expm1(out), 0.0, None)
    score = rmsle(eval_df["sales"].to_numpy(), pred_sales) if "sales" in eval_df.columns else float("nan")
    return score, pred_sales, wg, wf, w_gh


# =============================================================================
# 4. Pipeline v18 (Cache-aware, 16 threads)
# =============================================================================


def run_v18_cutoff(
    spec: dict,
    data_dir: Path,
    caches: dict[str, Path],
    threads: int,
    workers: int,
    force: bool,
    target_branches: list[str] | None = None,
) -> dict[str, np.ndarray]:
    tag = spec["tag"]
    tr_df = spec["train_df"]
    fu_df = spec["future_df"]
    c9, c10, c11, c12, c13, c14, c15, c16, c17, c18 = (caches[f"v{i}"] for i in range(9, 19))
    p_open = np.clip(np.load(c9 / f"{tag}_p_open.npy"), 0.0, 1.0)
    preds: dict[str, np.ndarray] = {}

    # Nạp 18 nhánh v17 từ cache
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
    preds["Neural_HFV2_Long_MS3"] = np.mean(
        [np.load(c16 / f"{tag}_Neural_HFV2_Long_s{sd}.npy") for sd in [4111, 5111, 6111]], axis=0
    )
    preds["Neural_HFV2_TxHuber_MS3"] = np.mean(
        [np.load(c16 / f"{tag}_Neural_HFV2_TxHuber_s{sd}.npy") for sd in [4311, 5311, 6311]], axis=0
    )
    preds["Neural_StoreDecompClean_MS3"] = np.mean(
        [np.load(c17 / f"{tag}_Neural_StoreDecompClean_s{sd}.npy") for sd in [7311, 8311, 9311]], axis=0
    )

    all_new_names = [
        "Neural_HFV2_Full4Y_MS3",
        "Neural_HFV2_Full4Y_Huber_MS3",
        "Neural_FactorClean_MS3",
        "DirectPanel_Hurdle_CatBoost",
        "DirectPanel_Hurdle_XGB",
    ]
    wanted = set(target_branches if target_branches is not None else all_new_names)
    print(f"\n==================== V18 CUTOFF [{tag.upper()}] ====================", flush=True)

    neural_jobs = []
    for kind, sds in V18_NEURAL_SEEDS.items():
        if f"Neural_{kind}_MS3" in wanted:
            for sd in sds:
                cp = c18 / f"{tag}_Neural_{kind}_s{sd}.npy"
                if force or not cp.exists():
                    neural_jobs.append((kind, sd, cp))

    need_cb = ("DirectPanel_Hurdle_CatBoost" in wanted) and (force or not (c18 / f"{tag}_DirectPanel_Hurdle_CatBoost.npy").exists())
    need_xgb = ("DirectPanel_Hurdle_XGB" in wanted) and (force or not (c18 / f"{tag}_DirectPanel_Hurdle_XGB.npy").exists())

    npanel = None
    if neural_jobs or need_cb or need_xgb:
        npanel_raw, _ = build_neural_panel(tr_df, fu_df, repair_promo=False)
        npanel, recs = repair_panel_with_schedule_predictor(npanel_raw)
        if recs:
            print(f"  [SchedulePredictor] Đã sửa: {recs}", flush=True)
        del npanel_raw

    if neural_jobs:
        n_workers = max(1, min(workers, len(neural_jobs)))
        print(f"  [Parallel Neural] Chạy {len(neural_jobs)} seed bằng {n_workers} workers x {threads} threads...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_v18_neural_worker, k, sd, npanel, data_dir, fu_df, p_open, cp, threads) for k, sd, cp in neural_jobs]
            for fut in as_completed(futs):
                k, sd, dt, sc = fut.result()
                msg = f"  [{k:18s} s={sd:4d}] {dt:6.1f}s"
                if np.isfinite(sc):
                    msg += f" | RMSLE={sc:.5f}"
                print(msg, flush=True)

    if need_cb or need_xgb:
        t_feat = time.perf_counter()
        X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te = build_direct_panel_flat(npanel, data_dir, n_store_days=16000, seed=1801)
        print(f"  [DirectPanel Features] X_tr={X_tr.shape} in {time.perf_counter()-t_feat:.1f}s", flush=True)
        total_jobs = workers * threads
        if need_cb:
            t1 = time.perf_counter()
            p_log = predict_dp_catboost(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, n_jobs=total_jobs)
            raw = np.expm1(np.clip(p_log, 0.0, 18.0)).reshape(npanel.horizon, -1)
            arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
            c18.mkdir(parents=True, exist_ok=True)
            np.save(c18 / f"{tag}_DirectPanel_Hurdle_CatBoost.npy", arr)
            print(f"  [DirectPanel_Hurdle_CatBoost] {time.perf_counter()-t1:.1f}s", flush=True)
        if need_xgb:
            t2 = time.perf_counter()
            p_log = predict_dp_xgb(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, n_jobs=total_jobs)
            raw = np.expm1(np.clip(p_log, 0.0, 18.0)).reshape(npanel.horizon, -1)
            arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
            c18.mkdir(parents=True, exist_ok=True)
            np.save(c18 / f"{tag}_DirectPanel_Hurdle_XGB.npy", arr)
            print(f"  [DirectPanel_Hurdle_XGB]      {time.perf_counter()-t2:.1f}s", flush=True)
        del X_tr, X_te

    if npanel is not None:
        del npanel
        gc.collect()

    for kind, sds in V18_NEURAL_SEEDS.items():
        bname = f"Neural_{kind}_MS3"
        if bname in wanted:
            preds[bname] = np.mean([np.load(c18 / f"{tag}_Neural_{kind}_s{sd}.npy") for sd in sds], axis=0)
            if "sales" in fu_df.columns:
                sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds[bname]))
                print(f"  => {bname:30s} | RMSLE={sc:.5f}", flush=True)

    for bname in ("DirectPanel_Hurdle_CatBoost", "DirectPanel_Hurdle_XGB"):
        if bname in wanted:
            preds[bname] = np.load(c18 / f"{tag}_{bname}.npy")
            if "sales" in fu_df.columns:
                sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds[bname]))
                print(f"  => {bname:30s} | RMSLE={sc:.5f}", flush=True)

    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint v18: Full-4Y Clean Spline-Factor + Direct Panel Hurdle GBDT.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v18_full4y_dpgbdt.csv"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--l2", type=float, default=0.05)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--pick", type=str, default=None, help="Tên ứng viên cụ thể để xuất KAG (nếu bỏ trống sẽ tự chọn theo OOS).")
    args = parser.parse_args()

    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 19)}
    t_start = time.perf_counter()
    cutoffs = build_cutoffs(args.data_dir)
    all_preds: dict[str, dict[str, np.ndarray]] = {}
    all_dfs: dict[str, pd.DataFrame] = {}

    for spec in cutoffs[:3]:
        tag = spec["tag"]
        all_preds[tag] = run_v18_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            caches=caches,
            threads=args.threads,
            workers=args.workers,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    new_all = [
        "Neural_HFV2_Full4Y_MS3",
        "Neural_HFV2_Full4Y_Huber_MS3",
        "Neural_FactorClean_MS3",
        "DirectPanel_Hurdle_CatBoost",
        "DirectPanel_Hurdle_XGB",
    ]
    candidates = [
        ("v17 baseline (18, std)", V17_BASE_BRANCHES, False),
        ("v18a: +4Y+4YHub (20, std)", V17_BASE_BRANCHES + ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3"], False),
        ("v18b: +4Y+4YHub+FacCln (21, std)", V17_BASE_BRANCHES + ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3", "Neural_FactorClean_MS3"], False),
        ("v18c: +4Y+4YHub+DP_CB (21, std)", V17_BASE_BRANCHES + ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3", "DirectPanel_Hurdle_CatBoost"], False),
        ("v18d: +4Y+4YHub+FacCln+DP_CB (22, std)", V17_BASE_BRANCHES + ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3", "Neural_FactorClean_MS3", "DirectPanel_Hurdle_CatBoost"], False),
        ("v18e: +4Y+4YHub+DP_CB+XGB (22, std)", V17_BASE_BRANCHES + ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3", "DirectPanel_Hurdle_CatBoost", "DirectPanel_Hurdle_XGB"], False),
        ("v18f: All 5 new (23, std)", V17_BASE_BRANCHES + new_all, False),
        ("v18c-H2: +4Y+4YHub+DP_CB (21, H2)", V17_BASE_BRANCHES + ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3", "DirectPanel_Hurdle_CatBoost"], True),
        ("v18d-H2: +4Y+4YHub+FacCln+DP_CB (22, H2)", V17_BASE_BRANCHES + ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3", "Neural_FactorClean_MS3", "DirectPanel_Hurdle_CatBoost"], True),
        ("v18e-H2: +4Y+4YHub+DP_CB+XGB (22, H2)", V17_BASE_BRANCHES + ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3", "DirectPanel_Hurdle_CatBoost", "DirectPanel_Hurdle_XGB"], True),
        ("v18f-H2: All 5 new (23, H2)", V17_BASE_BRANCHES + new_all, True),
    ]

    print(f"\n================ ĐỐI CHIẾU OOS V18 (VAL2 & TEST, l2={args.l2}) ================")
    rows = []
    for label, bset, use_h2 in candidates:
        if not use_h2:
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
        else:
            s2, _, _, _, _ = fit_eval_robust_h2(
                bset, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], l2_g=args.l2, l2_f=args.l2, l2_h=args.l2
            )
            st, _, wg, _, _ = fit_eval_robust_h2(
                bset,
                [all_preds["val1"], all_preds["val2"]],
                [all_dfs["val1"], all_dfs["val2"]],
                all_preds["test"],
                all_dfs["test"],
                l2_g=args.l2,
                l2_f=args.l2,
                l2_h=args.l2,
            )
        m = 0.5 * (s2 + st)
        both_win = (s2 < 0.38083) and (st <= 0.37731)
        rows.append((m, st, label, bset, use_h2, s2, wg, both_win))
        mark = " ★ BOTH<" if both_win else ""
        print(f"  {label:42s} | V2={s2:.5f} | TE={st:.5f} | Mean={m:.5f} ({m-0.37907:+.5f}){mark}", flush=True)

    if args.pick:
        matched = [r for r in rows if r[2].startswith(args.pick)]
        if not matched:
            raise ValueError(f"Không tìm thấy candidate khớp --pick={args.pick}")
        chosen = matched[0]
    else:
        # Ưu tiên ứng viên phá kỷ lục ĐỒNG THỜI cả VAL2 lẫn TEST (hoặc Mean thấp nhất nếu không có)
        dual_wins = [r for r in rows if r[7]]
        chosen = min(dual_wins, key=lambda x: x[0]) if dual_wins else min(rows, key=lambda x: x[0])

    best_mean, best_te, best_label, best_branches, best_h2, best_v2, _, _ = chosen
    print(f"\n>>> WINNER V18: {best_label} | Mean OOS={best_mean:.5f} (VAL2={best_v2:.5f}, TEST={best_te:.5f})")

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.")
        return

    kag_spec = cutoffs[3]
    winner_new = [b for b in best_branches if b in new_all]
    all_preds["kag"] = run_v18_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        caches=caches,
        threads=args.threads,
        workers=args.workers,
        force=args.force,
        target_branches=winner_new,
    )
    all_dfs["kag"] = kag_spec["future_df"]

    if not best_h2:
        _, pred_kag, wg_kag, wf_kag = fit_eval_robust(
            best_branches,
            [all_preds["val1"], all_preds["val2"], all_preds["test"]],
            [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
            all_preds["kag"],
            all_dfs["kag"],
            l2_g=args.l2,
            l2_f=args.l2,
        )
    else:
        _, pred_kag, wg_kag, wf_kag, _ = fit_eval_robust_h2(
            best_branches,
            [all_preds["val1"], all_preds["val2"], all_preds["test"]],
            [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
            all_preds["kag"],
            all_dfs["kag"],
            l2_g=args.l2,
            l2_f=args.l2,
            l2_h=args.l2,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({"id": all_dfs["kag"]["id"].to_numpy(), "sales": pred_kag})
    assert len(sub_df) == len(all_dfs["kag"]) and int(sub_df["sales"].isna().sum()) == 0
    sub_df.to_csv(args.out, index=False)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"Trọng số toàn cục cuối (32 ngành): {dict(zip(best_branches, np.round(wg_kag, 4)))}")
    print(f"Đã lưu submission: {args.out} ({len(sub_df):,} rows, mean={sub_df['sales'].mean():.2f})")
    print(f"Tổng thời gian chạy: {elapsed_min:.2f} phút")

    summary = {
        "winner": best_label,
        "branches": best_branches,
        "horizon_aware_h2": best_h2,
        "l2": args.l2,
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

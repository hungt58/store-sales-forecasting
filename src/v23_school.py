"""Sprint v23 Pillar 1: SCHOOL AND OFFICE SUPPLIES Aug16-31 Extrapolation Specialists!

Validates across FIVE OOS cutoffs — including historical `aug15` (2015-08-16..31) and
`aug16` (2016-08-16..31) PLUS `val1`, `val2`, `test` — to eliminate the July-only OOF blind spot!

Two orthogonal extrapolating models (ZERO tree ceiling when 2017 Aug16-31 promo hits 3.40):
  1. `SCHOOL_V23_PromoDeltaRidge`: Calibrated Hurdle + Huber/Ridge Linear-Spline Extrapolator
     with exact `p_now - p_ly` promo-delta, Sierra chain BTS surge velocity, & Store-52 peer fill.
  2. `SCHOOL_V23_DualAnchorNet_MS12`: 12-seed PyTorch Dual-Anchor network with explicit
     `(yoy_cal_anchor + chain_surge + promo_delta_ly)` linear skip + store/type embeddings + EMA.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from src.cpu_runtime import pin_worker_threads
from src.neural_models import NeuralPanelData, _known_calendar
from src.v19_core import SIERRA_AMAZONIA_STATES
from train_v14_seq_txoil import _load_oil_series


def build_school_v23_matrices(panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray | None = None):
    """Build exact feature matrices for SCHOOL with same-cal YoY promo delta, chain BTS surge, & Store-52 peer fill."""
    fam_idx = list(panel.families).index("SCHOOL AND OFFICE SUPPLIES")
    T, H, S = panel.cutoff, panel.horizon, panel.n_stores
    end = T + H

    raw_all = panel.sales[:T].reshape(T, S, panel.n_families)
    opened = np.nansum(raw_all, axis=-1) > 0
    y_raw = raw_all[:, :, fam_idx]
    dates = pd.DatetimeIndex(panel.dates[:end])
    eq = (dates[:T] >= "2016-04-16") & (dates[:T] <= "2016-05-16")
    valid = np.isfinite(y_raw) & opened & (~eq[:, None])
    y_log = np.where(valid, np.log1p(np.clip(y_raw, 0.0, None)), 0.0).astype(np.float32)

    p_cnt = np.clip(panel.promos[:end].reshape(end, S, panel.n_families)[:, :, fam_idx], 0.0, None).astype(np.float32)
    p_log = np.log1p(p_cnt).astype(np.float32)

    meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
    is_sierra = meta["state"].isin(SIERRA_AMAZONIA_STATES).to_numpy(dtype=np.float32)
    st_type = pd.Categorical(meta["type"]).codes.astype(np.int32)
    st_state = pd.Categorical(meta["state"]).codes.astype(np.int32)
    st_cluster = pd.Categorical(meta["cluster"]).codes.astype(np.int32)
    is_typeA = (meta["type"].to_numpy() == "A").astype(np.float32)
    is_typeD = (meta["type"].to_numpy() == "D").astype(np.float32)

    cal, hol = _known_calendar(panel, data_dir)
    oil_norm, oil_shock = _load_oil_series(panel, data_dir)

    doy = dates.dayofyear.to_numpy(dtype=np.float32)
    dow = dates.dayofweek.to_numpy(dtype=np.int64)
    dom = dates.day.to_numpy(dtype=np.float32)
    year = dates.year.to_numpy(dtype=np.float32) - 2015.0
    # Sierra BTS spans late July (~205) through mid September (~255), peaking ~235 (Aug 23)
    bts_sierra = np.exp(-0.5 * ((doy - 236.0) / 17.0) ** 2).astype(np.float32)
    bts_sierra_late = np.exp(-0.5 * ((doy - 244.0) / 14.0) ** 2).astype(np.float32)
    bts_coast = np.exp(-0.5 * ((doy - 108.0) / 18.0) ** 2).astype(np.float32)

    def _cum(a):
        z = np.zeros((a.shape[0] + 1, *a.shape[1:]), dtype=np.float64)
        np.cumsum(a, axis=0, out=z[1:])
        return z

    cy, cv = _cum(y_log * valid), _cum(valid.astype(np.float32))
    cpos = _cum(((y_log > 0) & valid).astype(np.float32))
    cp = _cum(p_log[:T] * valid)
    cp2 = _cum((p_log[:T] ** 2) * valid)
    cpy = _cum((p_log[:T] * y_log) * valid)

    # Region x Type peer series for Store-52 cold-start YoY fill & low-variance BTS surge!
    reg_type = (is_sierra.astype(np.int32) * 10 + st_type).astype(np.int32)
    uniq_rt = sorted(set(reg_type))
    rt_map = {k: i for i, k in enumerate(uniq_rt)}
    rt_idx = np.array([rt_map[k] for k in reg_type], dtype=np.int32)
    n_rt = len(uniq_rt)
    rt_cy, rt_cv = np.zeros((n_rt, T + 1)), np.zeros((n_rt, T + 1))
    for i in range(n_rt):
        sub = rt_idx == i
        rt_cy[i] = _cum(y_log[:, sub].sum(axis=1))
        rt_cv[i] = _cum(valid[:, sub].sum(axis=1).astype(np.float32))

    # Region-level (Sierra vs Coast) daily aggregates
    reg_cy = np.zeros((2, T + 1))
    reg_cv = np.zeros((2, T + 1))
    for r in (0, 1):
        sub = (is_sierra > 0.5) if r == 1 else (is_sierra <= 0.5)
        reg_cy[r] = _cum(y_log[:, sub].sum(axis=1))
        reg_cv[r] = _cum(valid[:, sub].sum(axis=1).astype(np.float32))

    # Store-level DOW profile (recent 56d)
    p_roll7 = pd.DataFrame(p_log).rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
    p_roll14 = pd.DataFrame(p_log).rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)
    p_roll28 = pd.DataFrame(p_log).rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)
    p_sierra_mean = p_log[:, is_sierra > 0.5].mean(axis=1)
    p_coast_mean = p_log[:, is_sierra <= 0.5].mean(axis=1)
    p_chain_mean = p_log.mean(axis=1)

    run0 = np.zeros((T + 1, S), dtype=np.float32)
    cur = np.full(S, 180.0, dtype=np.float32)
    run0[0] = cur
    for d in range(T):
        cur = np.where((y_log[d] > 0) & valid[d], 0.0, np.minimum(cur + 1.0, 365.0))
        run0[d + 1] = cur
    run0_log = np.log1p(run0)

    if full_tx is None:
        tx_mat = np.zeros((end, S), dtype=np.float32)
    else:
        tx_mat = full_tx[:end].astype(np.float32)

    def _rmean(c_arr, n_arr, e_idx, w, s_idx):
        e = np.maximum(0, e_idx)
        l = np.maximum(0, e - w)
        cnt = n_arr[e, s_idx] - n_arr[l, s_idx]
        return (c_arr[e, s_idx] - c_arr[l, s_idx]) / np.maximum(1.0, cnt), cnt

    def _rmean_g(c_arr, n_arr, e_idx, w, g_idx):
        e = np.maximum(0, e_idx)
        l = np.maximum(0, e - w)
        cnt = n_arr[g_idx, e] - n_arr[g_idx, l]
        return (c_arr[g_idx, e] - c_arr[g_idx, l]) / np.maximum(1.0, cnt), cnt

    def _featurize(orig_d: np.ndarray, targ_d: np.ndarray, s_idx: np.ndarray):
        h_val = (targ_d - orig_d + 1).astype(np.float32)
        m3, _ = _rmean(cy, cv, orig_d, 3, s_idx)
        m7, _ = _rmean(cy, cv, orig_d, 7, s_idx)
        m14, _ = _rmean(cy, cv, orig_d, 14, s_idx)
        m28, _ = _rmean(cy, cv, orig_d, 28, s_idx)
        m91, _ = _rmean(cy, cv, orig_d, 91, s_idx)
        m365, _ = _rmean(cy, cv, orig_d, 365, s_idx)
        occ14, _ = _rmean(cpos, cv, orig_d, 14, s_idx)
        occ28, _ = _rmean(cpos, cv, orig_d, 28, s_idx)
        occ91, _ = _rmean(cpos, cv, orig_d, 91, s_idx)

        # Peer (Region x Type) & Region averages for cold-start Store-52 YoY fill + chain surge!
        rti = rt_idx[s_idx]
        rgi = (is_sierra[s_idx] > 0.5).astype(np.int32)
        rt_m14, _ = _rmean_g(rt_cy, rt_cv, orig_d, 14, rti)
        rt_ly15, c_rt_ly = _rmean_g(rt_cy, rt_cv, targ_d - 365 + 8, 15, rti)
        rt_ly14_o, _ = _rmean_g(rt_cy, rt_cv, orig_d - 365, 14, rti)
        rt_ly28_o, _ = _rmean_g(rt_cy, rt_cv, orig_d - 365, 28, rti)

        rg_m14, _ = _rmean_g(reg_cy, reg_cv, orig_d, 14, rgi)
        rg_ly14_o, c_rg_lyo = _rmean_g(reg_cy, reg_cv, orig_d - 365, 14, rgi)
        rg_ly15, _ = _rmean_g(reg_cy, reg_cv, targ_d - 365 + 8, 15, rgi)
        rg_ly7, _ = _rmean_g(reg_cy, reg_cv, targ_d - 365 + 4, 7, rgi)

        # Exact same-calendar-date (365d) AND same-DOW (364d) last year!
        ly7_cal, cly7 = _rmean(cy, cv, targ_d - 365 + 4, 7, s_idx)
        ly15_cal, cly15 = _rmean(cy, cv, targ_d - 365 + 8, 15, s_idx)
        ly7_dow, _ = _rmean(cy, cv, targ_d - 364 + 4, 7, s_idx)
        ly14_o, cly14_o = _rmean(cy, cv, orig_d - 365, 14, s_idx)
        ly28_o, cly28_o = _rmean(cy, cv, orig_d - 365, 28, s_idx)
        ly2_15, cly2 = _rmean(cy, cv, targ_d - 730 + 8, 15, s_idx)

        # Peer-filled YoY for newly opened stores (like Store 52!)
        has_ly = (orig_d >= 380) & (cly15 >= 3) & (cly14_o >= 3)
        ly15_fill = np.where(has_ly, ly15_cal, np.where(c_rt_ly >= 5, rt_ly15 * np.clip((m28 + 0.2) / (rt_m14 + 0.2), 0.3, 2.5), m14))
        ly7_fill = np.where(has_ly, ly7_cal, ly15_fill)
        ly14_o_fill = np.where(has_ly, ly14_o, np.where(c_rt_ly >= 5, rt_ly14_o * np.clip((m28 + 0.2) / (rt_m14 + 0.2), 0.3, 2.5), m14))

        # Same-calendar-date last-year promo & EXACT promo delta vs last year!
        idx365 = np.maximum(0, targ_d - 365)
        p_now = p_log[targ_d, s_idx]
        p_raw = p_cnt[targ_d, s_idx]
        p_ly_pt = np.where(targ_d >= 365, p_log[idx365, s_idx], 0.0)
        p_ly_r7 = np.where(targ_d >= 365, p_roll7[idx365, s_idx], 0.0)
        p_o7 = p_roll7[np.maximum(0, orig_d - 1), s_idx]
        p_o14 = p_roll14[np.maximum(0, orig_d - 1), s_idx]
        p_o28 = p_roll28[np.maximum(0, orig_d - 1), s_idx]
        p_t7 = p_roll7[targ_d, s_idx]
        p_t14 = p_roll14[targ_d, s_idx]
        p_t28 = p_roll28[targ_d, s_idx]
        p_prev1 = p_log[np.maximum(0, targ_d - 1), s_idx]
        p_next1 = p_log[np.minimum(end - 1, targ_d + 1), s_idx]

        dp_yoy = np.where(targ_d >= 365, p_now - p_ly_r7, p_now - p_o28)
        dp_recent = p_now - p_o14

        # Empirical promo slope over 730d (regularized)
        lo730 = np.maximum(0, orig_d - 730)
        cnt730 = np.maximum(1.0, cv[orig_d, s_idx] - cv[lo730, s_idx])
        my730 = (cy[orig_d, s_idx] - cy[lo730, s_idx]) / cnt730
        mp730 = (cp[orig_d, s_idx] - cp[lo730, s_idx]) / cnt730
        mp2_730 = (cp2[orig_d, s_idx] - cp2[lo730, s_idx]) / cnt730
        mpy730 = (cpy[orig_d, s_idx] - cpy[lo730, s_idx]) / cnt730
        slope730 = np.clip((mpy730 - mp730 * my730) / (np.maximum(0.0, mp2_730 - mp730 ** 2) + 0.08), 0.0, 2.2)

        # Three clean, physically-grounded extrapolation anchors:
        # Anchor A: Last-year same-calendar + peer/store BTS surge velocity
        store_surge_14 = np.where(has_ly, np.clip(m14 - ly14_o_fill, -2.5, 3.5), 0.0)
        rt_surge_14 = np.where((orig_d >= 380) & (c_rt_ly >= 5), np.clip(rt_m14 - rt_ly14_o, -2.5, 3.5), 0.0)
        rg_surge_14 = np.where((orig_d >= 380) & (c_rg_lyo >= 10), np.clip(rg_m14 - rg_ly14_o, -2.5, 3.5), 0.0)
        blend_surge = 0.50 * store_surge_14 + 0.30 * rt_surge_14 + 0.20 * rg_surge_14

        anchor_yoy_surge = np.where(orig_d >= 380, ly15_fill + 0.70 * blend_surge, m14)
        # Anchor B: Same-calendar YoY seasonal step added onto current m14 (scale/level-invariant!)
        yoy_step_store = np.where(has_ly, ly15_fill - ly14_o_fill, rt_ly15 - rt_ly14_o)
        yoy_step_reg = np.where(orig_d >= 380, rg_ly15 - rg_ly14_o, 0.0)
        anchor_step_m14 = m14 + np.where(orig_d >= 380, 0.65 * yoy_step_store + 0.35 * yoy_step_reg, 0.0)
        # Anchor C: Promo-delta linear extrapolation from current level
        anchor_promo_lin = m14 + slope730 * dp_recent
        # Anchor D: Promo-delta linear extrapolation from last-year calendar anchor
        anchor_yoy_promo = ly15_fill + 0.45 * blend_surge + 0.55 * slope730 * dp_yoy

        sier = is_sierra[s_idx]
        tA = is_typeA[s_idx]
        tD = is_typeD[s_idx]
        dow_oh = np.eye(7, dtype=np.float32)[dow[targ_d]]

        # First 8 columns are explicit unbounded linear-extrapolation skip inputs!
        X = np.column_stack([
            anchor_yoy_surge, anchor_step_m14, anchor_promo_lin, anchor_yoy_promo,
            p_now, p_now * sier, dp_yoy * sier, p_now * tA * sier,
            p_raw, np.sqrt(p_raw), p_t7, p_t14, p_t28, p_o7, p_o14, p_o28,
            dp_yoy, dp_recent, p_ly_pt, p_ly_r7, p_prev1, p_next1,
            p_chain_mean[targ_d], p_sierra_mean[targ_d], p_coast_mean[targ_d],
            p_now * bts_sierra[targ_d] * sier, p_now * bts_sierra_late[targ_d] * sier,
            p_now * tD * sier, slope730,
            store_surge_14, rt_surge_14, rg_surge_14, blend_surge,
            yoy_step_store, yoy_step_reg,
            m3, m7, m14, m28, m91, m365, m3 - m14, m7 - m28, m14 - m28,
            occ14, occ28, occ91, run0_log[orig_d, s_idx],
            ly7_fill, ly15_fill, ly7_dow, ly14_o_fill, ly2_15,
            rt_m14, rt_ly15, rg_m14, rg_ly15, rg_ly7,
            h_val, h_val / 16.0, doy[targ_d] / 366.0, dom[targ_d] / 31.0, year[targ_d],
            bts_sierra[targ_d], bts_sierra_late[targ_d], bts_coast[targ_d],
            bts_sierra[targ_d] * sier, bts_sierra_late[targ_d] * sier, bts_coast[targ_d] * (1.0 - sier),
            sier, tA, tD, tx_mat[targ_d, s_idx], oil_norm[targ_d], oil_shock[targ_d],
        ]).astype(np.float32)
        X = np.hstack([X, dow_oh, cal[targ_d], hol[targ_d, s_idx]]).astype(np.float32)
        return X, s_idx, st_type[s_idx], st_state[s_idx], dow[targ_d]

    rng = np.random.default_rng(2301)
    days_all = np.arange(max(370, T - 1350), T)
    t1 = np.repeat(days_all, S)
    s1 = np.tile(np.arange(S), len(days_all))
    o1 = t1 - rng.integers(0, H, size=len(t1))

    # Up-sample July-September (Sierra Back-to-School) & recent 180 days!
    is_bts = (dates[t1].month >= 7) & (dates[t1].month <= 9)
    is_rec = t1 >= T - 150
    t2, s2 = t1[is_bts | is_rec], s1[is_bts | is_rec]
    o2 = t2 - rng.integers(0, H, size=len(t2))
    # Extra pass specifically for August 1-31 historical windows
    is_aug = dates[t1].month == 8
    t3, s3 = t1[is_aug], s1[is_aug]
    o3 = t3 - rng.integers(0, H, size=len(t3))

    t_tr = np.concatenate([t1, t2, t3])
    s_tr = np.concatenate([s1, s2, s3])
    o_tr = np.concatenate([o1, o2, o3])
    ok = valid[t_tr, s_tr]
    t_tr, s_tr, o_tr = t_tr[ok], s_tr[ok], o_tr[ok]

    X_tr, s_id_tr, tp_tr, st_tr, dow_tr = _featurize(o_tr, t_tr, s_tr)
    y_tr = y_log[t_tr, s_tr].astype(np.float32)
    age = (T - t_tr).astype(np.float32)
    sw = np.where(age <= 120, 1.8, np.where(age <= 400, 1.25, 0.85)).astype(np.float32)

    t_te = np.repeat(np.arange(T, end), S)
    s_te = np.tile(np.arange(S), H)
    o_te = np.full_like(t_te, T)
    X_te, s_id_te, tp_te, st_te, dow_te = _featurize(o_te, t_te, s_te)
    return (X_tr, y_tr, sw, s_id_tr, tp_tr, st_tr, dow_tr), (X_te, s_id_te, tp_te, st_te, dow_te)


def predict_school_v23_promo_delta_ridge(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray | None = None,
) -> np.ndarray:
    """Analytic Hurdle + Ridge/Huber Linear Extrapolator for SCHOOL (ZERO tree ceiling!)."""
    (X_tr, y_tr, sw, s_tr, tp_tr, st_tr, dow_tr), (X_te, s_te, tp_te, st_te, dow_te) = build_school_v23_matrices(
        panel, data_dir, full_tx=full_tx
    )
    S = panel.n_stores
    H = panel.horizon

    # Add store one-hot fixed effects for clean linear regression
    st_oh_tr = np.eye(S, dtype=np.float32)[s_tr]
    st_oh_te = np.eye(S, dtype=np.float32)[s_te]
    F_tr = np.hstack([X_tr, st_oh_tr])
    F_te = np.hstack([X_te, st_oh_te])

    scaler = StandardScaler()
    Xs_tr = np.clip(scaler.fit_transform(F_tr), -10.0, 10.0)
    Xs_te = np.clip(scaler.transform(F_te), -10.0, 10.0)

    # 1. Calibrated probability of sales > 0
    clf = LogisticRegression(C=0.4, max_iter=300)
    clf.fit(Xs_tr, (y_tr > 0).astype(np.int32), sample_weight=sw)
    p_pos = clf.predict_proba(Xs_te)[:, 1]

    # 2. Direct Ridge (MSE) + Positive-only Conditional Ridge + Huber Regressor
    reg_dir = Ridge(alpha=300.0)
    reg_dir.fit(Xs_tr, y_tr, sample_weight=sw)
    pred_dir = np.clip(reg_dir.predict(Xs_te), 0.0, 10.0)

    pos_m = y_tr > 0
    reg_pos = Ridge(alpha=250.0)
    reg_pos.fit(Xs_tr[pos_m], y_tr[pos_m], sample_weight=sw[pos_m])
    pred_hurdle = np.clip(p_pos * np.clip(reg_pos.predict(Xs_te), 0.0, 10.0), 0.0, 10.0)

    out = np.clip(0.45 * pred_dir + 0.55 * pred_hurdle, 0.0, 10.0)
    return out.reshape(H, S)


class _SchoolV23DualAnchorNet(nn.Module):
    def __init__(self, in_dim: int, n_stores: int, n_types: int, n_states: int, hidden: int = 160):
        super().__init__()
        self.s_emb = nn.Embedding(n_stores, 12)
        self.tp_emb = nn.Embedding(n_types, 4)
        self.st_emb = nn.Embedding(n_states, 6)
        self.dow_emb = nn.Embedding(7, 4)
        tot = in_dim + 26
        self.fc1 = nn.Linear(tot, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, hidden // 2)
        self.ln3 = nn.LayerNorm(hidden // 2)
        self.drop = nn.Dropout(0.12)
        # Explicit unbounded linear extrapolation skip on first 8 raw anchor/promo features!
        self.lin_skip = nn.Linear(8, 1)
        self.head_dir = nn.Linear(hidden // 2, 1)
        self.head_logit = nn.Linear(hidden // 2, 1)
        self.head_pos = nn.Linear(hidden // 2, 1)

    def forward(self, x_std, x_raw8, s_id, tp_id, st_id, dow_id):
        e = torch.cat([self.s_emb(s_id), self.tp_emb(tp_id), self.st_emb(st_id), self.dow_emb(dow_id)], dim=-1)
        h0 = F.silu(self.ln1(self.fc1(torch.cat([x_std, e], dim=-1))))
        h1 = h0 + self.drop(F.silu(self.ln2(self.fc2(h0))))
        h2 = F.silu(self.ln3(self.fc3(h1)))
        skip = self.lin_skip(x_raw8).squeeze(-1)
        p_pos = torch.sigmoid(self.head_logit(h2).squeeze(-1))
        pos_val = F.softplus(self.head_pos(h2).squeeze(-1) + skip)
        direct_val = F.softplus(self.head_dir(h2).squeeze(-1) + skip)
        pred = 0.55 * (p_pos * pos_val) + 0.45 * direct_val
        return pred, self.head_logit(h2).squeeze(-1), pos_val


def _train_school_v23_seed(
    X_tr_s, X_raw8_tr, y_tr, sw, s_tr, tp_tr, st_tr, dow_tr,
    X_te_s, X_raw8_te, s_te, tp_te, st_te, dow_te,
    n_stores: int, n_types: int, n_states: int, seed: int, steps: int = 1600,
) -> np.ndarray:
    pin_worker_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = len(y_tr)
    model = _SchoolV23DualAnchorNet(X_tr_s.shape[1], n_stores, n_types, n_states, hidden=160)
    ema = _SchoolV23DualAnchorNet(X_tr_s.shape[1], n_stores, n_types, n_states, hidden=160)
    ema.load_state_dict(model.state_dict())

    opt = torch.optim.AdamW(model.parameters(), lr=2.4e-3, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)

    tx_s = torch.from_numpy(X_tr_s)
    tx_r = torch.from_numpy(X_raw8_tr)
    ty = torch.from_numpy(y_tr)
    tsw = torch.from_numpy(sw)
    ts = torch.from_numpy(s_tr.astype(np.int64))
    ttp = torch.from_numpy(tp_tr.astype(np.int64))
    tst = torch.from_numpy(st_tr.astype(np.int64))
    tdow = torch.from_numpy(dow_tr.astype(np.int64))

    bs = 512
    probs = sw / sw.sum()
    for step in range(steps):
        idx = rng.choice(N, size=bs, replace=True, p=probs)
        pred, logit, pos_v = model(tx_s[idx], tx_r[idx], ts[idx], ttp[idx], tst[idx], tdow[idx])
        yb = ty[idx]
        pos_f = (yb > 0).float()
        # Pure MSE + Hurdle BCE + Conditional Positive MSE (NO Huber tail-shrinkage on right-skewed BTS surges!)
        l_mse = ((pred - yb) ** 2).mean()
        l_bce = F.binary_cross_entropy_with_logits(logit, pos_f)
        l_pos = (((pos_v - yb) ** 2) * pos_f).sum() / torch.clamp(pos_f.sum(), min=1.0)
        loss = l_mse + 0.14 * l_bce + 0.25 * l_pos
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if step >= steps // 3:
            with torch.no_grad():
                for ep, p in zip(ema.parameters(), model.parameters()):
                    ep.mul_(0.988).add_(p, alpha=0.012)

    ema.eval()
    with torch.no_grad():
        out, _, _ = ema(
            torch.from_numpy(X_te_s),
            torch.from_numpy(X_raw8_te),
            torch.from_numpy(s_te.astype(np.int64)),
            torch.from_numpy(tp_te.astype(np.int64)),
            torch.from_numpy(st_te.astype(np.int64)),
            torch.from_numpy(dow_te.astype(np.int64)),
        )
    return np.clip(out.numpy(), 0.0, 10.0)


def predict_school_v23_dual_anchor_ms12(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray | None = None,
    seeds: list[int] | None = None,
    max_workers: int = 12,
) -> np.ndarray:
    """12-seed Dual-Anchor SCHOOL Extrapolator with unbounded linear skip & EMA."""
    if seeds is None:
        seeds = [23101 + i for i in range(12)]
    (X_tr, y_tr, sw, s_tr, tp_tr, st_tr, dow_tr), (X_te, s_te, tp_te, st_te, dow_te) = build_school_v23_matrices(
        panel, data_dir, full_tx=full_tx
    )
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    X_tr_s = np.clip((X_tr - mu) / sd, -8.0, 8.0).astype(np.float32)
    X_te_s = np.clip((X_te - mu) / sd, -8.0, 8.0).astype(np.float32)
    X_raw8_tr = np.clip(X_tr[:, :8], -6.0, 10.0).astype(np.float32)
    X_raw8_te = np.clip(X_te[:, :8], -6.0, 10.0).astype(np.float32)

    n_stores = panel.n_stores
    n_types = int(max(tp_tr.max(), tp_te.max())) + 1
    n_states = int(max(st_tr.max(), st_te.max())) + 1

    with ProcessPoolExecutor(max_workers=min(max_workers, len(seeds))) as ex:
        futs = [
            ex.submit(
                _train_school_v23_seed,
                X_tr_s, X_raw8_tr, y_tr, sw, s_tr, tp_tr, st_tr, dow_tr,
                X_te_s, X_raw8_te, s_te, tp_te, st_te, dow_te,
                n_stores, n_types, n_states, sd_i,
            )
            for sd_i in seeds
        ]
        preds = [f.result() for f in futs]
    return np.mean(preds, axis=0).reshape(panel.horizon, panel.n_stores)

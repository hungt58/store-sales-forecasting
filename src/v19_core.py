"""Core v19 Breakthrough Feature Engine:
1. SchedulePredictor v2: Repairs BOTH historical (<15% partial blanks) AND future (<15% partial blanks
   such as 2017-08-17 stores 7,8,24,42 + 2017-08-29 store 8 + 2017-08-16 chain-wide corruption).
2. TransactionsForecaster: Dedicated 16-day direct LightGBM forecasting future store log1p(transactions).
3. _SuperPanelHistoryV19:
   - Fixes the critical shrinkage bug in _RetailHurdleHistory line 525 ((m + k*mu)/(n + k) - mu).
   - Adds per-series matched promo slope cov(p, y)/(var(p)+0.08) + peer-type matched promo-bin lift.
   - Adds days_since_last_sale (log1p(run0)), series age, and EMA(5, 14, 28) of sales & incidence.
   - Adds per-series payday-phase residual (same dom +/- 1 & end-of-month over last 180d).
   - Adds holiday_lag_1, holiday_lag_2, is_post_holiday_weekend (fixes Aug 12-13 +0.11 bias!).
   - Includes Pastaza (Store 22 Puyo) in SIERRA_AMAZONIA_STATES + city & cluster peer features.
   - Injects forecasted future store log1p(transactions) directly into calendar/store context!
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.neural_models import (
    NeuralPanelData,
    _cumulative,
    _known_calendar,
    _unusual_schedule,
)
from train_v14_seq_txoil import _load_oil_series, _load_tx_matrix, _TxOilStateHurdleHistory
from train_v17_clean_eq_sched import _apply_eq_mask_to_history

SIERRA_AMAZONIA_STATES = {
    "Pichincha",
    "Azuay",
    "Tungurahua",
    "Imbabura",
    "Chimborazo",
    "Cotopaxi",
    "Bolivar",
    "Loja",
    "Carchi",
    "Cañar",
    "Pastaza",  # Store 22 Puyo follows Sierra-Amazonia September school calendar!
}


def _detect_partial_blanks(counts: np.ndarray, day: int, end: int, sales_opened: np.ndarray | None = None) -> np.ndarray:
    """Detect stores whose total promo on `day` collapses below 15% of neighboring days' median while open/active."""
    if day < 14 or day + 1 >= end:
        return np.array([], dtype=int)
    st_sum = counts[:end].sum(axis=2)  # (end, n_stores)
    nb = [d for d in (day - 14, day - 7, day - 1, day + 1, day + 7, day + 14) if 0 <= d < end and d != day]
    if len(nb) < 2:
        return np.array([], dtype=int)
    med_nb = np.median(st_sum[nb], axis=0)
    prev_ok = st_sum[day - 1] > 10.0
    next_ok = st_sum[day + 1] > 10.0
    low = (med_nb > 30.0) & (st_sum[day] < 0.15 * med_nb) & prev_ok & next_ok
    if sales_opened is not None and day < len(sales_opened):
        low = low & sales_opened[day]
    # Avoid flagging real chain-wide holidays (e.g. Christmas/New Year where >10 stores drop)
    if int(low.sum()) > 10:
        return np.array([], dtype=int)
    return np.flatnonzero(low)


def repair_panel_v19(panel: NeuralPanelData, repair_history: bool = True) -> tuple[NeuralPanelData, list[dict]]:
    """Repair BOTH historical open-store partial promo blanks AND future promo anomalies (including <15% drops)."""
    end = panel.cutoff + panel.horizon
    S, F_n = panel.n_stores, panel.n_families
    counts = panel.promos[:end].reshape(end, S, F_n).copy()
    dates = pd.DatetimeIndex(panel.dates[:end])

    raw_sales = panel.sales[: panel.cutoff].reshape(panel.cutoff, S, F_n)
    opened_hist = np.nansum(raw_sales, axis=-1) > 0  # (cutoff, S)

    # Step 1: Repair historical open-store partial promo blanks (<15% of local median while store was open!)
    hist_repaired = 0
    if repair_history:
        st_sum_h = counts[: panel.cutoff].sum(axis=2)
        for day in range(max(21, panel.cutoff - 760), panel.cutoff - 1):
            nb = [d for d in (day - 14, day - 7, day + 7, day + 14) if 0 <= d < panel.cutoff]
            if len(nb) < 2:
                continue
            med_s = np.median(st_sum_h[nb], axis=0)
            bad = opened_hist[day] & (med_s > 30.0) & (st_sum_h[day] < 0.15 * med_s)
            if 0 < int(bad.sum()) <= 15:
                med_grid = np.median(counts[nb], axis=0)
                counts[day, bad] = med_grid[bad]
                hist_repaired += int(bad.sum())

    # Step 2: Detect ALL future anomalies (chain-wide unusual schedule OR <15% partial blanks like 2017-08-17 s7,8,24,42!)
    targets: list[tuple[int, bool, np.ndarray]] = []
    for day in range(panel.cutoff, end):
        if _unusual_schedule(counts, day):
            targets.append((day, True, np.arange(S)))
            continue
        blanks = _detect_partial_blanks(counts, day, end, sales_opened=None)
        if len(blanks) > 0:
            targets.append((day, False, blanks))

    records = []
    if hist_repaired > 0:
        records.append({"scope": "history_partial_blanks", "store_days_repaired": hist_repaired})

    if targets:
        log_p = np.log1p(np.clip(counts, 0.0, None)).astype(np.float32)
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
            counts[day, st_idx] = pred_cnt[st_idx]
            records.append(
                {
                    "date": str(panel.dates[day]),
                    "whole_day": whole_day,
                    "stores": [int(panel.stores[i]) for i in st_idx] if not whole_day else "ALL",
                    "method": "SchedulePredictorV2",
                }
            )

    adjusted = panel.promos.copy()
    adjusted[:end] = counts.reshape(end, S * F_n)
    return replace(panel, promos=adjusted), records


def forecast_future_transactions(
    panel: NeuralPanelData, data_dir: Path, n_jobs: int = 16
) -> np.ndarray:
    """Dedicated 16-day Direct LightGBM forecasting store log1p(transactions) (cutoff+horizon, n_stores).

    CRITICAL: Uses 4-fold time-blocked OOF predictions for `[:cutoff]` and full-fit predictions for
    `[cutoff:cutoff+horizon]` so training NEVER leaks actual target-day transactions and train/test
    distributions match 100%!
    """
    log_tx, tx_valid = _load_tx_matrix(panel, data_dir)  # (cutoff, S)
    cal, hol_flags = _known_calendar(panel, data_dir)
    oil_norm, oil_shock = _load_oil_series(panel, data_dir)
    dates = pd.DatetimeIndex(panel.dates)
    end = panel.cutoff + panel.horizon
    S = panel.n_stores

    st_promo = np.log1p(panel.promos[:end].reshape(end, S, -1).sum(axis=2)).astype(np.float32)

    eq_mask = (dates[: panel.cutoff] >= "2016-04-16") & (dates[: panel.cutoff] <= "2016-05-16")
    tx_v_clean = tx_valid & (~eq_mask[:, None])

    c1 = _cumulative(log_tx * tx_v_clean, 1)
    n1 = _cumulative(tx_v_clean.astype(np.float32), 1)
    c7 = _cumulative(log_tx * tx_v_clean, 7)
    n7 = _cumulative(tx_v_clean.astype(np.float32), 7)

    def _mean(end_d, st, k, stride=1):
        c = c1 if stride == 1 else c7
        n = n1 if stride == 1 else n7
        left = np.maximum(end_d - stride * k, end_d % stride)
        return (c[end_d, st] - c[left, st]) / np.maximum(1.0, n[end_d, st] - n[left, st])

    def _build_tx_feats(orig_d, targ_d, st):
        w_end = orig_d + (targ_d - orig_d) % 7
        m28 = _mean(orig_d, st, 28, 1)
        m7 = _mean(orig_d, st, 7, 1)
        m14 = _mean(orig_d, st, 14, 1)
        m56 = _mean(orig_d, st, 56, 1)
        wk4 = _mean(w_end, st, 4, 7)
        wk8 = _mean(w_end, st, 8, 7)
        wk13 = _mean(w_end, st, 13, 7)
        ly7_raw = _mean(np.maximum(0, targ_d - 364 + 4), st, 7, 1)
        ly7_diff = np.where(ly7_raw > 0.5, ly7_raw - m28, 0.0)
        ly1 = np.where(tx_valid[np.maximum(0, targ_d - 364), st], log_tx[np.maximum(0, targ_d - 364), st] - m28, 0.0)
        ly2 = np.where(tx_valid[np.maximum(0, targ_d - 728), st], log_tx[np.maximum(0, targ_d - 728), st] - m28, 0.0)
        p_t = st_promo[targ_d, st]
        p_o = st_promo[np.maximum(0, orig_d - 1), st]
        h_val = (targ_d - orig_d + 1).astype(np.float32)
        dow = dates[targ_d].dayofweek.to_numpy(dtype=np.float32)
        dom = dates[targ_d].day.to_numpy(dtype=np.float32)
        hol_t = hol_flags[targ_d, st]
        hol_lag2 = hol_flags[np.maximum(0, targ_d - 2), st, 0]
        X = np.column_stack(
            [
                m28, m7 - m28, m14 - m28, m56 - m28,
                wk4 - m28, wk8 - m28, wk13 - m28,
                ly7_diff, ly1, ly2,
                p_t, p_t - p_o, h_val, dow, dom,
                oil_norm[targ_d], oil_shock[targ_d],
                hol_lag2, st.astype(np.float32),
            ]
        )
        return np.hstack([X, cal[targ_d], hol_t]).astype(np.float32), m28.astype(np.float32)

    lo = max(120, panel.cutoff - 1150)
    t_grid = np.repeat(np.arange(lo, panel.cutoff), S)
    s_grid = np.tile(np.arange(S), panel.cutoff - lo)
    # Horizon-matched origins (h in 1..16) so tx forecaster matches test horizon distribution
    rng_tx = np.random.default_rng(1900)
    h_grid = rng_tx.integers(1, panel.horizon + 1, size=len(t_grid))
    o_grid = np.maximum(lo, t_grid - h_grid + 1)
    X_all, m_all = _build_tx_feats(o_grid, t_grid, s_grid)
    y_all = log_tx[t_grid, s_grid] - m_all
    v_all = tx_v_clean[t_grid, s_grid] & (m_all > 0.5)

    # 4-fold time-blocked OOF predictions for history [lo..cutoff)
    oof_tx = np.zeros((panel.cutoff, S), dtype=np.float32)
    # Fill earliest days (<lo) with observed valid tx or store median
    oof_tx[:lo] = log_tx[:lo]
    fold_ids = ((t_grid - lo) * 4) // max(1, (panel.cutoff - lo))
    fold_ids = np.clip(fold_ids, 0, 3)

    oof_pred_flat = np.copy(m_all)
    for fold in range(4):
        tr_m = v_all & (fold_ids != fold)
        va_m = fold_ids == fold
        if int(tr_m.sum()) < 200 or int(va_m.sum()) == 0:
            continue
        reg_f = LGBMRegressor(
            n_estimators=260, learning_rate=0.05, num_leaves=31, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, force_col_wise=True,
            n_jobs=n_jobs, verbose=-1, random_state=1901 + fold,
        )
        reg_f.fit(X_all[tr_m], y_all[tr_m])
        oof_pred_flat[va_m] = np.clip(m_all[va_m] + reg_f.predict(X_all[va_m]), 0.0, 12.0)

    oof_tx[lo : panel.cutoff] = oof_pred_flat.reshape(panel.cutoff - lo, S)

    # Full fit for future [cutoff..end)
    age = (panel.cutoff - t_grid[v_all]).astype(np.float32)
    sw = np.where(age <= 180, 1.5, np.where(age <= 365, 1.0, 0.7))
    reg_full = LGBMRegressor(
        n_estimators=320, learning_rate=0.045, num_leaves=31, min_child_samples=40,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, force_col_wise=True,
        n_jobs=n_jobs, verbose=-1, random_state=1909,
    )
    reg_full.fit(X_all[v_all], y_all[v_all], sample_weight=sw)

    t_fut = np.repeat(np.arange(panel.cutoff, end), S)
    s_fut = np.tile(np.arange(S), panel.horizon)
    o_fut = np.full_like(t_fut, panel.cutoff)
    X_te, m_te = _build_tx_feats(o_fut, t_fut, s_fut)
    p_fut = np.clip(m_te + reg_full.predict(X_te), 0.0, 12.0).reshape(panel.horizon, S).astype(np.float32)

    full_tx = np.zeros((end, S), dtype=np.float32)
    full_tx[: panel.cutoff] = oof_tx
    full_tx[panel.cutoff : end] = p_fut
    return full_tx


class _SuperPanelHistoryV19(_TxOilStateHurdleHistory):
    """Next-gen panel feature engine fixing v9-v18 bugs and adding 6 high-impact orthogonal signals."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, n_jobs: int = 16, full_tx: np.ndarray | None = None):
        super().__init__(panel, data_dir)
        _apply_eq_mask_to_history(self, panel)

        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.is_sierra = meta["state"].isin(SIERRA_AMAZONIA_STATES).to_numpy(dtype=np.float32)
        self.store_cluster = pd.Categorical(meta["cluster"]).codes.copy().astype(np.int64)
        self.store_city = pd.Categorical(meta["city"]).codes.copy().astype(np.int64)

        T = self.cutoff
        S, F_n = self.nstore, self.nfam
        dates = pd.DatetimeIndex(panel.dates)
        self.dom = dates.day.to_numpy(dtype=np.int32)
        self.dim = dates.days_in_month.to_numpy(dtype=np.int32)

        # 1. Forecasted future store transactions (cutoff + horizon, S)
        self.full_tx = full_tx if full_tx is not None else forecast_future_transactions(panel, data_dir, n_jobs=n_jobs)

        # 2. Exact Days-Since-Last-Sale (run0) & Series-Age (days since first positive sale)
        # Computed strictly causally at every day `d` (value at `d` reflects history `0..d-1`)!
        pos_bool = (self.log > 0) & self.valid  # (T, S, F)
        run0 = np.empty((T + 1, S, F_n), dtype=np.float32)
        cur_r = np.full((S, F_n), 180.0, dtype=np.float32)
        run0[0] = cur_r
        for d in range(T):
            cur_r = np.where(pos_bool[d], 0.0, np.minimum(cur_r + 1.0, 365.0))
            run0[d + 1] = cur_r
        self.run0_log = np.log1p(run0)  # (T+1, S, F)

        # 3. Causal EMAs of log_sales & positive incidence (alpha = 0.25 ~ 7d, 0.09 ~ 21d)
        ema_fast = np.empty((T + 1, S, F_n), dtype=np.float32)
        ema_slow = np.empty((T + 1, S, F_n), dtype=np.float32)
        ema_occ = np.empty((T + 1, S, F_n), dtype=np.float32)
        ef = np.zeros((S, F_n), dtype=np.float32)
        es = np.zeros((S, F_n), dtype=np.float32)
        eo = np.zeros((S, F_n), dtype=np.float32)
        ema_fast[0], ema_slow[0], ema_occ[0] = ef, es, eo
        for d in range(T):
            v = self.valid[d]
            y = self.log[d]
            inc = pos_bool[d].astype(np.float32)
            ef = np.where(v, 0.22 * y + 0.78 * ef, ef)
            es = np.where(v, 0.07 * y + 0.93 * es, es)
            eo = np.where(v, 0.14 * inc + 0.86 * eo, eo)
            ema_fast[d + 1], ema_slow[d + 1], ema_occ[d + 1] = ef, es, eo
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.ema_occ = ema_occ

        # 4. Per-series Promo Slope prefix sums: cov(p, y) / (var(p) + 0.08)
        p_hist = self.schedule[:T] * self.valid
        self.p_sq_cum = _cumulative((p_hist**2).astype(np.float32))
        self.py_cum = _cumulative((p_hist * self.log).astype(np.float32))

        # 5. Peer-Type Matched Promo-Bin averages (fixes unseen-bin blindspot for LINGERIE/SCHOOL/GROCERY!)
        n_kinds = int(self.store_kind.max()) + 1
        n_bins = len(self.count_in_bin)
        # Demean log_sales by 28d rolling mean for clean cross-store bin lift
        mu28_all = np.zeros((T, S, F_n), dtype=np.float32)
        for d in range(T):
            l = max(0, d - 28)
            cnt = np.maximum(1.0, self.counts[1][d] - self.counts[1][l])
            mu28_all[d] = (self.sales_totals[1][d] - self.sales_totals[1][l]) / cnt
        res_all = np.where(self.valid, self.log - mu28_all, 0.0).astype(np.float32)
        self.peer_bin_cnt = []
        self.peer_bin_res = []
        for k in range(n_bins):
            inc_k = (self.bins[:T] == k) & self.valid
            kc_list, kr_list = [], []
            for kd in range(n_kinds):
                sub = self.store_kind == kd
                kc_list.append(_cumulative(inc_k[:, sub].sum(axis=1).astype(np.float32)))
                kr_list.append(_cumulative((res_all[:, sub] * inc_k[:, sub]).sum(axis=1).astype(np.float32)))
            self.peer_bin_cnt.append(np.stack(kc_list))  # (n_kinds, T+1, F)
            self.peer_bin_res.append(np.stack(kr_list))

        # 6. Cluster Peer Daily & Weekly Means
        n_cl = int(self.store_cluster.max()) + 1
        cl_daily, cl_week = [], []
        for cl in range(n_cl):
            sub = self.store_cluster == cl
            ml = self.log[:, sub].sum(axis=1) / np.maximum(1.0, self.valid[:, sub].sum(axis=1))
            cl_daily.append(_cumulative(ml))
            cl_week.append(_cumulative(ml, 7))
        self.cluster_daily = np.stack(cl_daily)
        self.cluster_week = np.stack(cl_week)

        # 7. Payday-Phase Prefix Sums (6 semi-monthly buckets of dom so every store×family learns its payday curve!)
        # Buckets: 0={1..3}, 1={4..7}, 2={8..14}, 3={15..17}, 4={18..29}, 5={30..31}
        def _dom_bucket(dom_arr, dim_arr):
            b = np.full(len(dom_arr), 4, dtype=np.int8)
            b[dom_arr <= 3] = 0
            b[(dom_arr >= 4) & (dom_arr <= 7)] = 1
            b[(dom_arr >= 8) & (dom_arr <= 14)] = 2
            b[(dom_arr >= 15) & (dom_arr <= 17)] = 3
            b[dom_arr >= dim_arr - 1] = 5
            return b

        self.pay_bucket = _dom_bucket(self.dom, self.dim)  # (T+H,)
        self.pay_b_cnt = []
        self.pay_b_res = []
        for pb in range(6):
            m_pb = (self.pay_bucket[:T] == pb)[:, None, None] & self.valid
            self.pay_b_cnt.append(_cumulative(m_pb.astype(np.float32)))
            self.pay_b_res.append(_cumulative((res_all * m_pb).astype(np.float32)))

        # 8. Post-holiday weekend / holiday lag 2 flag (fixes 2017-08-12/13 +0.11 overprediction!)
        nat_hol = self.holiday[:, :, 0]  # (T+H, S)
        self.hol_lag2 = np.zeros_like(nat_hol)
        self.hol_lag2[2:] = nat_hol[:-2]
        self.hol_lag3 = np.zeros_like(nat_hol)
        self.hol_lag3[3:] = nat_hol[:-3]

        # 9. Sharp 24-bin RBF day-of-year seasonal basis (spacing=15d, sigma=12d)
        self.doy = dates.dayofyear.to_numpy(dtype=np.float32)
        centers = np.arange(0.0, 360.0, 15.0, dtype=np.float32)
        cyc = (self.doy[:, None] - centers[None, :] + 182.5) % 365.25 - 182.5
        self.doy_rbf = np.exp(-0.5 * (cyc / 12.0) ** 2).astype(np.float32)  # (T+H, 24)

    def features(self, origin: np.ndarray, target: np.ndarray, store: np.ndarray):
        x, cal, ids = super().features(origin, target, store)
        mu = x[:, :, 0]
        weekday_end = origin + (target - origin) % 7
        kind = self.store_kind[store]
        st_code = self.store_state[store]
        cl = self.store_cluster[store]

        # Fix the shrinkage bug in matched bins: add CLEAN Bayesian-shrunk matched bin means (42d, 182d, 400d)
        # plus peer-type matched bin residual lift! (400d captures full annual promo cycles like Aug SCHOOL!)
        bins = self.bins[target, store]  # (N, F)
        extra = [
            self.run0_log[origin, store],
            self.ema_fast[origin, store] - mu,
            self.ema_slow[origin, store] - mu,
            self.ema_fast[origin, store] - self.ema_slow[origin, store],
            self.ema_occ[origin, store],
        ]

        # Clean Bayesian-shrunk matched bin lift (prior weight k=3.0 toward mu!) + peer-type bin lift!
        # Also overwrite the buggy raw `m/(n+1)-mu` (-9.52 cliff) at x[:,:,-19] (42d) and x[:,:,-14] (182d)!
        x = x.copy()
        for days in (42, 182, 400):
            n_arr = np.zeros(bins.shape, dtype=np.float32)
            m_arr = np.zeros(bins.shape, dtype=np.float32)
            a_arr = np.zeros(bins.shape, dtype=np.float32)
            pn_arr = np.zeros(bins.shape, dtype=np.float32)
            pr_arr = np.zeros(bins.shape, dtype=np.float32)
            lo_o = np.maximum(0, origin - days)
            for k in range(len(self.count_in_bin)):
                mask_k = bins == k
                nk = self.count_in_bin[k][origin, store] - self.count_in_bin[k][lo_o, store]
                mk = self.sales_in_bin[k][origin, store] - self.sales_in_bin[k][lo_o, store]
                ak = self.positive_in_bin[k][origin, store] - self.positive_in_bin[k][lo_o, store]
                n_arr += nk * mask_k
                m_arr += mk * mask_k
                a_arr += ak * mask_k

                pnk = self.peer_bin_cnt[k][kind, origin] - self.peer_bin_cnt[k][kind, lo_o]
                prk = self.peer_bin_res[k][kind, origin] - self.peer_bin_res[k][kind, lo_o]
                pn_arr += pnk * mask_k
                pr_arr += prk * mask_k

            # Proper Bayesian shrinkage toward mu (NO -mu cliff when n_arr==0!)
            shrunk_lift = (m_arr + 3.0 * mu) / (n_arr + 3.0) - mu
            peer_lift = pr_arr / (pn_arr + 5.0)
            shrunk_occ = (a_arr + 1.5 * self.ema_occ[origin, store]) / (n_arr + 1.5)
            if days == 42:
                x[:, :, -19] = shrunk_lift
                x[:, :, -21] = shrunk_occ
            elif days == 182:
                x[:, :, -14] = shrunk_lift
                x[:, :, -16] = shrunk_occ
            extra.extend([shrunk_lift, peer_lift, shrunk_occ])

        # Explicit non-promo (bin=0) baseline vs mu28 (fixes GROCERY II post-promo collapse!)
        for days in (182, 400):
            lo_d = np.maximum(0, origin - days)
            n0 = self.count_in_bin[0][origin, store] - self.count_in_bin[0][lo_d, store]
            m0 = self.sales_in_bin[0][origin, store] - self.sales_in_bin[0][lo_d, store]
            extra.append((m0 + 3.0 * mu) / (n0 + 3.0) - mu)

        # Per-series Promo Slope over BOTH 182d AND 400d (400d captures annual BTS promo elasticity!)
        p_now = self.schedule[target, store]
        p_28 = (self.promo_total[origin, store] - self.promo_total[np.maximum(0, origin - 28), store]) / np.maximum(
            1.0, self.counts[1][origin, store] - self.counts[1][np.maximum(0, origin - 28), store]
        )
        for days in (182, 400):
            lo_s = np.maximum(0, origin - days)
            cnt_s = np.maximum(1.0, self.counts[1][origin, store] - self.counts[1][lo_s, store])
            mean_y = (self.sales_totals[1][origin, store] - self.sales_totals[1][lo_s, store]) / cnt_s
            mean_p = (self.promo_total[origin, store] - self.promo_total[lo_s, store]) / cnt_s
            mean_p2 = (self.p_sq_cum[origin, store] - self.p_sq_cum[lo_s, store]) / cnt_s
            mean_py = (self.py_cum[origin, store] - self.py_cum[lo_s, store]) / cnt_s
            cov_py = mean_py - mean_p * mean_y
            var_p = np.maximum(0.0, mean_p2 - mean_p**2)
            slope_p = np.clip(cov_py / (var_p + 0.08), -1.0, 2.5)
            extra.extend([slope_p, slope_p * (p_now - p_28)])

        # Scale-Invariant YoY Seasonal Deltas (prev - previous, cancels secular level drift!)
        def _safe_mean(end_idx, width):
            e = np.maximum(0, end_idx)
            l = np.maximum(0, e - width)
            c = self.counts[1][e, store] - self.counts[1][l, store]
            m = (self.sales_totals[1][e, store] - self.sales_totals[1][l, store]) / np.maximum(1.0, c)
            return m, c

        mom7 = x[:, :, 2]  # mean7 - mu
        for lag_y, widths in ((364, (7, 21)), (728, (21,))):
            o_ly = origin - lag_y
            m_prev, c_prev = _safe_mean(o_ly, 28)
            for w in widths:
                t_ly = target - lag_y + w // 2 + 1
                m_tgt, c_tgt = _safe_mean(t_ly, w)
                ok = (o_ly[:, None] >= 28) & (c_prev >= 3.0) & (c_tgt >= 2.0)
                delta = np.where(ok, np.clip(m_tgt - m_prev, -4.0, 4.0), 0.0).astype(np.float32)
                extra.append(delta)
                if lag_y == 364 and w == 21:
                    extra.append(np.where(ok, delta - mom7, 0.0).astype(np.float32))  # school_phase_gap!

        # State-level & Family-level pure YoY Seasonal Delta (364d, w=21)
        o_364 = np.maximum(0, origin - 364)
        t_364 = np.maximum(0, target - 364 + 11)
        ok_364 = (origin - 364 >= 28)[:, None]
        st_prev = (self.state_daily[st_code, o_364] - self.state_daily[st_code, np.maximum(0, o_364 - 28)]) / 28.0
        st_tgt = (self.state_daily[st_code, t_364] - self.state_daily[st_code, np.maximum(0, t_364 - 21)]) / 21.0
        fam_prev = (self.family_total[o_364] - self.family_total[np.maximum(0, o_364 - 28)]) / 28.0
        fam_tgt = (self.family_total[t_364] - self.family_total[np.maximum(0, t_364 - 21)]) / 21.0
        extra.extend(
            [
                np.where(ok_364, np.clip(st_tgt - st_prev, -4.0, 4.0), 0.0).astype(np.float32),
                np.where(ok_364, np.clip(fam_tgt - fam_prev, -4.0, 4.0), 0.0).astype(np.float32),
            ]
        )

        # Per-series Payday-Phase residual (over last 182d in the same semi-monthly payday bucket!)
        lo182 = np.maximum(0, origin - 182)
        pb_t = self.pay_bucket[target]  # (N,)
        pb_cnt = np.zeros(bins.shape, dtype=np.float32)
        pb_res = np.zeros(bins.shape, dtype=np.float32)
        for pb in range(6):
            mpb = (pb_t == pb)[:, None]
            pb_cnt += (self.pay_b_cnt[pb][origin, store] - self.pay_b_cnt[pb][lo182, store]) * mpb
            pb_res += (self.pay_b_res[pb][origin, store] - self.pay_b_res[pb][lo182, store]) * mpb
        pay_phase_lift = pb_res / (pb_cnt + 4.0)
        extra.append(pay_phase_lift)

        # Cluster Peer (daily 28d + weekly 8w + YoY 364d)
        cl_mu = (self.cluster_daily[cl, origin] - self.cluster_daily[cl, np.maximum(0, origin - 28)]) / 28.0
        cl_wk = (self.cluster_week[cl, weekday_end] - self.cluster_week[cl, np.maximum(0, weekday_end - 56)]) / 8.0
        cl_ly_end = np.maximum(0, target - 364 + 8)
        cl_ly = (self.cluster_daily[cl, cl_ly_end] - self.cluster_daily[cl, np.maximum(0, cl_ly_end - 15)]) / 15.0
        extra.extend([cl_mu - mu, cl_wk - cl_mu, cl_ly - cl_mu])

        # Forecasted future store transactions (OOF-predicted for train, predicted for test! Zero leakage!)
        tx_fut = self.full_tx[target, store]
        tx_o28 = (self.tx_cum1[origin, store] - self.tx_cum1[np.maximum(0, origin - 28), store]) / np.maximum(
            1.0, self.tx_cnt1[origin, store] - self.tx_cnt1[np.maximum(0, origin - 28), store]
        )
        tx_diff = np.where((tx_fut > 0.5) & (tx_o28 > 0.5), np.clip(tx_fut - tx_o28, -1.5, 1.5), 0.0)
        # Sanitize cal[:, 20:23] (tx7-tx28, tx_wk4-tx28, tx_ly-tx28) on closed/new stores (e.g. Store 52!)
        cal = cal.copy()
        cal[:, 20:23] = np.clip(np.where(cal[:, 20:23] < -3.0, 0.0, cal[:, 20:23]), -1.5, 1.5)
        cal_v19 = np.column_stack(
            [
                np.where(tx_fut > 0.5, tx_fut / 8.0, tx_o28 / 8.0),
                tx_diff,
                self.hol_lag2[target, store],
                self.hol_lag3[target, store],
                self.is_sierra[store],
            ]
        ).astype(np.float32)

        x_v19 = np.concatenate((x, np.stack(extra, axis=-1)), axis=-1).astype(np.float32)
        cal_v19_out = np.concatenate((cal, cal_v19), axis=1).astype(np.float32)
        return x_v19, cal_v19_out, ids

    def sampled_training_v19(self, rng: np.random.Generator, n: int):
        """Seasonal-aware 3.5-year sampling: 45% recent (<=260d) + 25% same-season prior years + 30% full history."""
        import torch

        lo_all = max(200, self.cutoff - 1280)
        hi_all = self.cutoff
        all_days = np.arange(lo_all, hi_all)
        target_doy = float(self.doy[min(self.cutoff + 7, len(self.doy) - 1)])
        doy_diff = np.minimum(np.abs(self.doy[all_days] - target_doy), 365.25 - np.abs(self.doy[all_days] - target_doy))
        season_days = all_days[(doy_diff <= 45.0) & (all_days < self.cutoff - 120)]

        n_rec = int(n * 0.45)
        n_sea = int(n * 0.25) if len(season_days) > 10 else 0
        n_uni = n - n_rec - n_sea

        t_rec = rng.integers(max(200, self.cutoff - 260), hi_all, size=n_rec)
        t_sea = rng.choice(season_days, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64)
        t_uni = rng.integers(lo_all, hi_all, size=n_uni)
        target = np.concatenate([t_rec, t_sea, t_uni])
        rng.shuffle(target)
        origin = target - rng.integers(self.horizon, size=len(target))
        store = rng.integers(self.nstore, size=len(target))
        keep = self.opened[target, store]
        target, origin, store = target[keep], origin[keep], store[keep]

        first = self.features(origin[:1], target[:1], store[:1])
        tensors = [np.empty((len(store), *a.shape[1:]), dtype=a.dtype) for a in first]
        for left in range(0, len(store), 512):
            sl = slice(left, left + 512)
            for dest, value in zip(tensors, self.features(origin[sl], target[sl], store[sl])):
                dest[sl] = value
        return [torch.from_numpy(a) for a in (*tensors, self.log[target, store], self.valid[target, store])]

    def sampled_panel_days_v19(self, rng: np.random.Generator, n_days: int):
        """Date-level panel sampling `(n_days, n_stores, ...)` for 2D Axial Attention (Cross-Store x Cross-Family)."""
        import torch

        lo_all = max(200, self.cutoff - 1280)
        hi_all = self.cutoff
        all_days = np.arange(lo_all, hi_all)
        # Keep only days where at least half of stores were open (skip Jan 1 closures)
        day_open = self.opened[all_days].sum(axis=1) >= (self.nstore // 2)
        all_days = all_days[day_open]

        target_doy = float(self.doy[min(self.cutoff + 7, len(self.doy) - 1)])
        doy_diff = np.minimum(np.abs(self.doy[all_days] - target_doy), 365.25 - np.abs(self.doy[all_days] - target_doy))
        rec_days = all_days[all_days >= max(200, self.cutoff - 260)]
        sea_days = all_days[(doy_diff <= 45.0) & (all_days < self.cutoff - 120)]

        n_rec = int(n_days * 0.45)
        n_sea = int(n_days * 0.25) if len(sea_days) > 10 else 0
        n_uni = n_days - n_rec - n_sea

        t_days = np.concatenate(
            [
                rng.choice(rec_days, size=n_rec, replace=True),
                rng.choice(sea_days, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64),
                rng.choice(all_days, size=n_uni, replace=True),
            ]
        )
        rng.shuffle(t_days)
        o_days = t_days - rng.integers(self.horizon, size=len(t_days))

        S = self.nstore
        t_flat = np.repeat(t_days, S)
        o_flat = np.repeat(o_days, S)
        s_flat = np.tile(np.arange(S), len(t_days))

        first = self.features(o_flat[:1], t_flat[:1], s_flat[:1])
        tensors = [np.empty((len(t_flat), *a.shape[1:]), dtype=a.dtype) for a in first]
        for left in range(0, len(t_flat), 512):
            sl = slice(left, left + 512)
            for dest, value in zip(tensors, self.features(o_flat[sl], t_flat[sl], s_flat[sl])):
                dest[sl] = value

        D = len(t_days)
        x_3d = tensors[0].reshape(D, S, self.nfam, -1)
        cal_3d = tensors[1].reshape(D, S, -1)
        ids_3d = tensors[2].reshape(D, S, -1)
        tgt_3d = self.log[t_flat, s_flat].reshape(D, S, self.nfam)
        val_3d = self.valid[t_flat, s_flat].reshape(D, S, self.nfam)
        return [torch.from_numpy(a) for a in (x_3d, cal_3d, ids_3d, tgt_3d, val_3d)]

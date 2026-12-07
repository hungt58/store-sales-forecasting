"""Sprint v23 Pillar 2: Recent-2017 Residual + Promo-Elasticity Suite (Corporación Favorita 1st Place Secret!).

100% ORTHOGONAL to `_SuperPanelHistoryV19/V20/V22`:
  - Trains STRICTLY on the clean Recent-2017 regime (`>= 2017-01-05`) — ZERO 2013–2016 level drift,
    ZERO earthquake distortion, ZERO stale 2015 promo dilution (fixes GROCERY II +0.69 shift,
    LINGERIE x2.08 promo wave, LAWN AND GARDEN x2.71 promo wave, HOME & KITCHEN II x1.75!).
  - Predicts Residual Target `r = log1p(sales) - base_dow_28` (centered across all 1,782 series!).
  - Includes Store-52 cold-start peer transfer (`peer_type_fam`, `peer_state_fam`, `peer_yoy_delta`).
  - Three diverse, fast models:
      1. `V23_Recent2017_Resid_LGBM`      (Global Horizon-Split `h=1..4` vs `h=5..16` LGBM)
      2. `V23_Recent2017_Resid_CatBoost`  (Global Oblivious Trees CatBoost depth=7)
      3. `V23_Recent2017_ByFam_LGBM`      (33 Per-Family Recent-2017 Residual LGBMs)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from src.cpu_runtime import pin_worker_threads
from src.neural_models import NeuralPanelData, _cumulative, _known_calendar
from src.v22_breakthrough import build_granular_holidays_v22
from train_v14_seq_txoil import _load_oil_series


class _Recent2017DataV23:
    """Self-contained raw-panel feature builder for Recent-2017 Residual forecasting."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray):
        self.panel = panel
        self.T = panel.cutoff
        self.H = panel.horizon
        self.S = panel.n_stores
        self.F = panel.n_families
        self.end = self.T + self.H

        sales_3d = panel.sales[: self.T].reshape(self.T, self.S, self.F)
        opened = np.nansum(sales_3d, axis=-1) > 0
        dates = pd.DatetimeIndex(panel.dates[: self.end])
        eq = (dates[: self.T] >= "2016-04-16") & (dates[: self.T] <= "2016-05-16")
        valid_3d = np.isfinite(sales_3d) & opened[:, :, None] & (~eq[:, None, None])
        y_3d = np.where(valid_3d, np.log1p(np.clip(sales_3d, 0.0, None)), 0.0).astype(np.float32)

        self.y_3d = y_3d
        self.valid_3d = valid_3d
        self.dates = dates
        self.dow = dates.dayofweek.to_numpy(dtype=np.int32)
        self.dom = dates.day.to_numpy(dtype=np.int32)
        self.dim = dates.days_in_month.to_numpy(dtype=np.int32)

        # Cumulative sums for fast exact origin-safe rolling windows
        self.cy = _cumulative(y_3d, 1)
        self.cy2 = _cumulative(y_3d ** 2, 1)
        self.cv = _cumulative(valid_3d.astype(np.float32), 1)
        self.cz = _cumulative(((y_3d == 0.0) & valid_3d).astype(np.float32), 1)

        # Exact DOW cumulative sums: shape (7, T+1, S, F)
        self.dow_cy = np.zeros((7, self.T + 1, self.S, self.F), dtype=np.float64)
        self.dow_cv = np.zeros((7, self.T + 1, self.S, self.F), dtype=np.float64)
        for d in range(7):
            m = (self.dow[: self.T] == d)[:, None, None] & valid_3d
            self.dow_cy[d] = _cumulative(np.where(m, y_3d, 0.0), 1)
            self.dow_cv[d] = _cumulative(m.astype(np.float32), 1)

        # Days since last non-zero sale & days since last zero
        run0 = np.zeros((self.T + 1, self.S, self.F), dtype=np.float32)
        runpos = np.zeros((self.T + 1, self.S, self.F), dtype=np.float32)
        c0 = np.full((self.S, self.F), 60.0, dtype=np.float32)
        cp = np.full((self.S, self.F), 60.0, dtype=np.float32)
        run0[0], runpos[0] = c0, cp
        for t in range(self.T):
            v = valid_3d[t]
            pos = (y_3d[t] > 0.0) & v
            zer = (y_3d[t] == 0.0) & v
            c0 = np.where(pos, 0.0, np.where(v, np.minimum(c0 + 1.0, 180.0), c0))
            cp = np.where(zer, 0.0, np.where(v, np.minimum(cp + 1.0, 180.0), cp))
            run0[t + 1], runpos[t + 1] = c0, cp
        self.run0_log = np.log1p(run0)
        self.runpos_log = np.log1p(runpos)

        # Promo arrays (all T+H known!)
        p_raw = np.clip(panel.promos[: self.end].reshape(self.end, self.S, self.F), 0.0, None).astype(np.float32)
        p_log = np.log1p(p_raw).astype(np.float32)
        self.p_raw = p_raw
        self.p_log = p_log
        self.p_m1 = np.concatenate([p_log[:1], p_log[:-1]], axis=0)
        self.p_p1 = np.concatenate([p_log[1:], p_log[-1:]], axis=0)
        self.p_m7 = np.concatenate([np.repeat(p_log[:1], 7, axis=0), p_log[:-7]], axis=0)
        self.p_p7 = np.concatenate([p_log[7:], np.repeat(p_log[-1:], 7, axis=0)], axis=0)

        # Cumulative promo & promo*y for RECENT-90d empirical promo elasticity!
        self.cp_all = _cumulative(p_log, 1)
        self.cp_raw_all = _cumulative(p_raw, 1)
        self.cp_tr = _cumulative(p_log[: self.T] * valid_3d, 1)
        self.cp2_tr = _cumulative((p_log[: self.T] ** 2) * valid_3d, 1)
        self.cpy_tr = _cumulative((p_log[: self.T] * y_3d) * valid_3d, 1)

        # Store & Family promo aggregates
        self.st_promo = p_log.mean(axis=2)  # (end, S)
        self.fm_promo = p_log.mean(axis=1)  # (end, F)
        self.cst_p = _cumulative(self.st_promo, 1)
        self.cfm_p = _cumulative(self.fm_promo, 1)

        # Store metadata + peer groups for Store-52 cold-start YoY/seasonal transfer!
        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.st_type = pd.Categorical(meta["type"]).codes.astype(np.int32)
        self.st_state = pd.Categorical(meta["state"]).codes.astype(np.int32)
        self.st_cluster = pd.Categorical(meta["cluster"]).codes.astype(np.int32)
        self.n_types = int(self.st_type.max()) + 1
        self.n_states = int(self.st_state.max()) + 1

        # Peer (store_type, family) and (state, family) cumulative sales
        self.tp_cy = np.zeros((self.n_types, self.T + 1, self.F), dtype=np.float64)
        self.tp_cv = np.zeros((self.n_types, self.T + 1, self.F), dtype=np.float64)
        for k in range(self.n_types):
            sub = self.st_type == k
            self.tp_cy[k] = _cumulative(y_3d[:, sub].sum(axis=1), 1)
            self.tp_cv[k] = _cumulative(valid_3d[:, sub].sum(axis=1).astype(np.float32), 1)

        self.st_cy = np.zeros((self.n_states, self.T + 1, self.F), dtype=np.float64)
        self.st_cv = np.zeros((self.n_states, self.T + 1, self.F), dtype=np.float64)
        for k in range(self.n_states):
            sub = self.st_state == k
            self.st_cy[k] = _cumulative(y_3d[:, sub].sum(axis=1), 1)
            self.st_cv[k] = _cumulative(valid_3d[:, sub].sum(axis=1).astype(np.float32), 1)

        # Calendar, granular holidays, OOF tx, oil
        self.cal, _ = _known_calendar(panel, data_dir)
        self.hol12 = build_granular_holidays_v22(panel, data_dir)  # (end, S, 12)
        self.tx = full_tx[: self.end].astype(np.float32)
        self.ctx = _cumulative(self.tx, 1)
        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)
        self.is_last_wed = ((self.dow == 2) & ((self.dim - self.dom) < 7)).astype(np.float32)
        self.days_to_payday = np.minimum(
            np.where(self.dom <= 15, 15 - self.dom, self.dim - self.dom),
            np.where(self.dom >= 15, self.dom - 15, self.dom),
        ).astype(np.float32)

    def _rmean(self, c_arr, n_arr, e_idx, w, s_idx, f_idx):
        e = np.maximum(0, e_idx)
        l = np.maximum(0, e - w)
        cnt = n_arr[e, s_idx, f_idx] - n_arr[l, s_idx, f_idx]
        return (c_arr[e, s_idx, f_idx] - c_arr[l, s_idx, f_idx]) / np.maximum(1.0, cnt), cnt

    def featurize(self, orig_d: np.ndarray, targ_d: np.ndarray, s_idx: np.ndarray, f_idx: np.ndarray):
        """Return (X, base_dow28) for arbitrary (origin, target, store, family) index arrays."""
        h = (targ_d - orig_d + 1).astype(np.float32)
        tdow = self.dow[targ_d]

        # Exact recent rolling means & stds
        m3, _ = self._rmean(self.cy, self.cv, orig_d, 3, s_idx, f_idx)
        m7, _ = self._rmean(self.cy, self.cv, orig_d, 7, s_idx, f_idx)
        m14, _ = self._rmean(self.cy, self.cv, orig_d, 14, s_idx, f_idx)
        m28, c28 = self._rmean(self.cy, self.cv, orig_d, 28, s_idx, f_idx)
        m56, _ = self._rmean(self.cy, self.cv, orig_d, 56, s_idx, f_idx)
        m91, _ = self._rmean(self.cy, self.cv, orig_d, 91, s_idx, f_idx)

        m28_sq, _ = self._rmean(self.cy2, self.cv, orig_d, 28, s_idx, f_idx)
        sd28 = np.sqrt(np.maximum(0.0, m28_sq - m28 ** 2))
        z14, _ = self._rmean(self.cz, self.cv, orig_d, 14, s_idx, f_idx)
        z28, _ = self._rmean(self.cz, self.cv, orig_d, 28, s_idx, f_idx)
        z56, _ = self._rmean(self.cz, self.cv, orig_d, 56, s_idx, f_idx)

        # Exact DOW-matched recent baselines (28d, 56d, 91d)
        lo28 = np.maximum(0, orig_d - 28)
        lo56 = np.maximum(0, orig_d - 56)
        lo91 = np.maximum(0, orig_d - 91)
        dc28 = self.dow_cv[tdow, orig_d, s_idx, f_idx] - self.dow_cv[tdow, lo28, s_idx, f_idx]
        d28 = np.where(dc28 >= 1.0, (self.dow_cy[tdow, orig_d, s_idx, f_idx] - self.dow_cy[tdow, lo28, s_idx, f_idx]) / np.maximum(1.0, dc28), m28)
        dc56 = self.dow_cv[tdow, orig_d, s_idx, f_idx] - self.dow_cv[tdow, lo56, s_idx, f_idx]
        d56 = np.where(dc56 >= 1.0, (self.dow_cy[tdow, orig_d, s_idx, f_idx] - self.dow_cy[tdow, lo56, s_idx, f_idx]) / np.maximum(1.0, dc56), m56)
        dc91 = self.dow_cv[tdow, orig_d, s_idx, f_idx] - self.dow_cv[tdow, lo91, s_idx, f_idx]
        d91 = np.where(dc91 >= 1.0, (self.dow_cy[tdow, orig_d, s_idx, f_idx] - self.dow_cy[tdow, lo91, s_idx, f_idx]) / np.maximum(1.0, dc91), m91)

        # Smooth anchor baseline for residual target (shrunk toward d56 if dc28 < 4)
        base_dow = np.where(dc28 >= 3.0, 0.70 * d28 + 0.30 * d56, 0.50 * d56 + 0.50 * m28).astype(np.float32)

        # Same-DOW point lags (1w, 2w, 3w, 4w prior to target if < orig_d, else nearest available)
        w_shift = ((targ_d - orig_d) // 7 + 1) * 7
        lag1w = np.maximum(0, targ_d - w_shift)
        lag2w = np.maximum(0, lag1w - 7)
        lag3w = np.maximum(0, lag1w - 14)
        y_l1w = np.where(self.valid_3d[lag1w, s_idx, f_idx], self.y_3d[lag1w, s_idx, f_idx], d28)
        y_l2w = np.where(self.valid_3d[lag2w, s_idx, f_idx], self.y_3d[lag2w, s_idx, f_idx], d56)
        y_l3w = np.where(self.valid_3d[lag3w, s_idx, f_idx], self.y_3d[lag3w, s_idx, f_idx], d56)

        # Peer-group momentum & YoY seasonal delta (works even for cold-start Store 52!)
        tpc = self.st_type[s_idx]
        stc = self.st_state[s_idx]
        tp_m7 = (self.tp_cy[tpc, orig_d, f_idx] - self.tp_cy[tpc, np.maximum(0, orig_d - 7), f_idx]) / np.maximum(1.0, self.tp_cv[tpc, orig_d, f_idx] - self.tp_cv[tpc, np.maximum(0, orig_d - 7), f_idx])
        tp_m28 = (self.tp_cy[tpc, orig_d, f_idx] - self.tp_cy[tpc, lo28, f_idx]) / np.maximum(1.0, self.tp_cv[tpc, orig_d, f_idx] - self.tp_cv[tpc, lo28, f_idx])
        st_m7 = (self.st_cy[stc, orig_d, f_idx] - self.st_cy[stc, np.maximum(0, orig_d - 7), f_idx]) / np.maximum(1.0, self.st_cv[stc, orig_d, f_idx] - self.st_cv[stc, np.maximum(0, orig_d - 7), f_idx])
        st_m28 = (self.st_cy[stc, orig_d, f_idx] - self.st_cy[stc, lo28, f_idx]) / np.maximum(1.0, self.st_cv[stc, orig_d, f_idx] - self.st_cv[stc, lo28, f_idx])

        # Peer YoY seasonal delta (15d around t-364 vs 28d before origin-364) — scale-invariant & works for Store 52!
        e364 = np.maximum(0, targ_d - 364 + 8)
        l364 = np.maximum(0, e364 - 15)
        eo364 = np.maximum(0, orig_d - 364)
        lo364 = np.maximum(0, eo364 - 28)
        tp_ly_t = (self.tp_cy[tpc, e364, f_idx] - self.tp_cy[tpc, l364, f_idx]) / np.maximum(1.0, self.tp_cv[tpc, e364, f_idx] - self.tp_cv[tpc, l364, f_idx])
        tp_ly_o = (self.tp_cy[tpc, eo364, f_idx] - self.tp_cy[tpc, lo364, f_idx]) / np.maximum(1.0, self.tp_cv[tpc, eo364, f_idx] - self.tp_cv[tpc, lo364, f_idx])
        peer_yoy_delta = np.where(orig_d >= 400, tp_ly_t - tp_ly_o, 0.0)

        # Own-series YoY seasonal delta (fallback to peer_yoy_delta for Store 52!)
        own_ly_t, c_olt = self._rmean(self.cy, self.cv, e364, 15, s_idx, f_idx)
        own_ly_o, c_olo = self._rmean(self.cy, self.cv, eo364, 28, s_idx, f_idx)
        own_yoy_delta = np.where((orig_d >= 400) & (c_olt >= 3) & (c_olo >= 5), own_ly_t - own_ly_o, peer_yoy_delta)

        # Recent-90d empirical promo elasticity (captures 2017 promo regime!)
        lo90 = np.maximum(0, orig_d - 90)
        cnt90 = np.maximum(1.0, self.cv[orig_d, s_idx, f_idx] - self.cv[lo90, s_idx, f_idx])
        my90 = (self.cy[orig_d, s_idx, f_idx] - self.cy[lo90, s_idx, f_idx]) / cnt90
        mp90 = (self.cp_tr[orig_d, s_idx, f_idx] - self.cp_tr[lo90, s_idx, f_idx]) / cnt90
        mp2_90 = (self.cp2_tr[orig_d, s_idx, f_idx] - self.cp2_tr[lo90, s_idx, f_idx]) / cnt90
        mpy90 = (self.cpy_tr[orig_d, s_idx, f_idx] - self.cpy_tr[lo90, s_idx, f_idx]) / cnt90
        slope90 = np.clip((mpy90 - mp90 * my90) / (np.maximum(0.0, mp2_90 - mp90 ** 2) + 0.06), -0.5, 2.0)

        # Future promo + cannibalization + 2017 regime shift ratio
        p_now = self.p_log[targ_d, s_idx, f_idx]
        p_raw = self.p_raw[targ_d, s_idx, f_idx]
        p_o28 = (self.cp_all[orig_d, s_idx, f_idx] - self.cp_all[lo28, s_idx, f_idx]) / np.maximum(1.0, orig_d - lo28)
        p_o7 = (self.cp_all[orig_d, s_idx, f_idx] - self.cp_all[np.maximum(0, orig_d - 7), s_idx, f_idx]) / np.maximum(1.0, orig_d - np.maximum(0, orig_d - 7))
        p_raw_o28 = (self.cp_raw_all[orig_d, s_idx, f_idx] - self.cp_raw_all[lo28, s_idx, f_idx]) / np.maximum(1.0, orig_d - lo28)
        dp_28 = p_now - p_o28
        p_ratio = np.clip((p_raw + 0.25) / (p_raw_o28 + 0.25), 0.0, 10.0)
        lin_promo_eff = slope90 * dp_28

        # Store & Family promo deltas
        sp_now = self.st_promo[targ_d, s_idx]
        sp_o28 = (self.cst_p[orig_d, s_idx] - self.cst_p[lo28, s_idx]) / np.maximum(1.0, orig_d - lo28)
        fp_now = self.fm_promo[targ_d, f_idx]
        fp_o28 = (self.cfm_p[orig_d, f_idx] - self.cfm_p[lo28, f_idx]) / np.maximum(1.0, orig_d - lo28)

        # OOF transactions delta
        tx_now = self.tx[targ_d, s_idx]
        tx_o28 = (self.ctx[orig_d, s_idx] - self.ctx[lo28, s_idx]) / np.maximum(1.0, orig_d - lo28)

        # Same-DOW promo lag difference
        p_l1w = self.p_log[lag1w, s_idx, f_idx]

        X = np.column_stack([
            # Anchor & level context
            base_dow, m3 - base_dow, m7 - base_dow, m14 - base_dow, m28 - base_dow, m56 - base_dow,
            m3 - m14, m7 - m28, m14 - m56, m28 - m91,
            d28 - d56, d56 - d91, d28 - m28, d56 - m56,
            y_l1w - base_dow, y_l2w - base_dow, y_l3w - base_dow,
            sd28, z14, z28, z56, self.run0_log[orig_d, s_idx, f_idx], self.runpos_log[orig_d, s_idx, f_idx],
            # Peer & YoY deltas
            tp_m7 - tp_m28, st_m7 - st_m28, peer_yoy_delta, own_yoy_delta,
            # 2017 promo elasticity & future window
            p_now, p_raw / 50.0, p_o7, p_o28, dp_28, p_now - p_o7, p_now - p_l1w,
            p_ratio, slope90, lin_promo_eff,
            self.p_m1[targ_d, s_idx, f_idx] - p_now,
            self.p_p1[targ_d, s_idx, f_idx] - p_now,
            self.p_m7[targ_d, s_idx, f_idx] - p_now,
            self.p_p7[targ_d, s_idx, f_idx] - p_now,
            sp_now, sp_now - sp_o28, fp_now, fp_now - fp_o28,
            # Traffic, Oil, Horizon, Calendar
            tx_now, tx_now - tx_o28, self.oil_norm[targ_d], self.oil_shock[targ_d],
            h, tdow.astype(np.float32), self.dom[targ_d].astype(np.float32),
            self.days_to_payday[targ_d], self.is_last_wed[targ_d],
            s_idx.astype(np.float32), f_idx.astype(np.float32),
            tpc.astype(np.float32), stc.astype(np.float32), self.st_cluster[s_idx].astype(np.float32),
        ]).astype(np.float32)
        X = np.hstack([X, self.cal[targ_d], self.hol12[targ_d, s_idx]]).astype(np.float32)
        return X, base_dow

    def build_recent_dataset(self, start_date: str = "2017-01-05", n_horizons_per_day: int = 3, seed: int = 2307):
        """Sample Recent-2017 training pairs (origin, target, store, family) with multiple horizons."""
        rng = np.random.default_rng(seed)
        start_idx = int(np.searchsorted(self.dates[: self.T], pd.Timestamp(start_date)))
        days = np.arange(max(60, start_idx), self.T)
        S, F = self.S, self.F

        ts_list, os_list, ss_list, fs_list = [], [], [], []
        # Deterministic stratified horizons across [0..15] for low variance!
        h_buckets = [(0, 4), (4, 10), (10, 16)] if n_horizons_per_day == 3 else [(0, 8), (8, 16)]
        for lo_h, hi_h in h_buckets:
            t_grid = np.repeat(days, S * F)
            sf = np.tile(np.arange(S * F), len(days))
            s_grid = sf // F
            f_grid = sf % F
            # Day-level random horizon within bucket so all stores/fams share coherent origin per pass
            h_day = rng.integers(lo_h, hi_h, size=len(days))
            o_grid = t_grid - np.repeat(h_day, S * F)
            ok = (o_grid >= 56) & self.valid_3d[t_grid, s_grid, f_grid]
            ts_list.append(t_grid[ok])
            os_list.append(o_grid[ok])
            ss_list.append(s_grid[ok])
            fs_list.append(f_grid[ok])

        t_tr = np.concatenate(ts_list)
        o_tr = np.concatenate(os_list)
        s_tr = np.concatenate(ss_list)
        f_tr = np.concatenate(fs_list)

        X_tr, base_tr = self.featurize(o_tr, t_tr, s_tr, f_tr)
        y_tr = (self.y_3d[t_tr, s_tr, f_tr] - base_tr).astype(np.float32)
        h_tr = (t_tr - o_tr + 1).astype(np.int32)
        # Gentle recency weight favoring May–Aug 2017
        age = (self.T - t_tr).astype(np.float32)
        sw_tr = np.exp(-age / 140.0).astype(np.float32)

        # Test grid (H x S x F)
        t_te = np.repeat(np.arange(self.T, self.end), S * F)
        sf_te = np.tile(np.arange(S * F), self.H)
        s_te = sf_te // F
        f_te = sf_te % F
        o_te = np.full_like(t_te, self.T)
        X_te, base_te = self.featurize(o_te, t_te, s_te, f_te)
        h_te = (t_te - o_te + 1).astype(np.int32)
        return (X_tr, y_tr, sw_tr, h_tr, f_tr), (X_te, base_te, h_te, f_te)


def predict_v23_recent2017_suite(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    n_jobs: int = 16,
) -> dict[str, np.ndarray]:
    """Train all 3 Recent-2017 Residual models and return dict of (H, S*F) expm1-ready sales arrays."""
    builder = _Recent2017DataV23(panel, data_dir, full_tx)
    (X_tr, y_tr, sw_tr, h_tr, f_tr), (X_te, base_te, h_te, f_te) = builder.build_recent_dataset(
        start_date="2017-01-05", n_horizons_per_day=3, seed=2307
    )
    H, S, F = panel.horizon, panel.n_stores, panel.n_families
    out: dict[str, np.ndarray] = {}

    # 1. Global Horizon-Split LGBM (h=1..4 vs h=5..16) on Recent-2017 Residual
    pred_lgbm = np.zeros(len(X_te), dtype=np.float64)
    for mask_tr, mask_te, seed in [
        (h_tr <= 4, h_te <= 4, 2311),
        (h_tr >= 5, h_te >= 5, 2312),
    ]:
        m_l = LGBMRegressor(
            objective="regression",
            n_estimators=1100,
            learning_rate=0.032,
            num_leaves=63,
            min_child_samples=45,
            subsample=0.82,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.5,
            reg_lambda=8.0,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        m_l.fit(X_tr[mask_tr], y_tr[mask_tr], sample_weight=sw_tr[mask_tr])
        pred_lgbm[mask_te] = np.clip(base_te[mask_te] + m_l.predict(X_te[mask_te]), 0.0, 14.0)
    out["V23_Recent2017_Resid_LGBM"] = np.expm1(pred_lgbm).reshape(H, S * F)

    # 2. Global Oblivious-Tree CatBoost on Recent-2017 Residual (2 seeds x 8t in parallel = 16t & crash-safe!)
    def _fit_cb(sd: int) -> np.ndarray:
        cb = CatBoostRegressor(
            loss_function="RMSE",
            iterations=1400,
            learning_rate=0.045,
            depth=7,
            l2_leaf_reg=10.0,
            random_seed=sd,
            thread_count=min(8, max(1, n_jobs // 2)),
            verbose=0,
        )
        cb.fit(X_tr, y_tr, sample_weight=sw_tr)
        return np.clip(base_te + cb.predict(X_te), 0.0, 14.0)

    with ThreadPoolExecutor(max_workers=2) as ex:
        p_cbs = list(ex.map(_fit_cb, [2321, 2322]))
    pred_cb = np.mean(p_cbs, axis=0)
    out["V23_Recent2017_Resid_CatBoost"] = np.expm1(pred_cb).reshape(H, S * F)

    # 3. 33 Per-Family Recent-2017 Residual LGBMs (parallel 8w x 2t -> super fast!)
    pred_bf = np.zeros(len(X_te), dtype=np.float64)

    def _fit_one_fam(fam_i: int) -> tuple[int, np.ndarray]:
        pin_worker_threads(2)
        mtr = f_tr == fam_i
        mte = f_te == fam_i
        m = LGBMRegressor(
            objective="regression",
            n_estimators=550,
            learning_rate=0.032,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.82,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=6.0,
            random_state=2330 + fam_i,
            n_jobs=2,
            verbose=-1,
        )
        m.fit(X_tr[mtr], y_tr[mtr], sample_weight=sw_tr[mtr])
        return fam_i, np.clip(base_te[mte] + m.predict(X_te[mte]), 0.0, 14.0)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for fam_i, pf in ex.map(_fit_one_fam, range(F)):
            pred_bf[f_te == fam_i] = pf
    out["V23_Recent2017_ByFam_LGBM"] = np.expm1(pred_bf).reshape(H, S * F)

    return out

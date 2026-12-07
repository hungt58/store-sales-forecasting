"""Sprint v22 Breakthrough Pillars on `_V22SuperHistory` (Granular Holidays + Long-Weekend + Future Promo Window + Last-Wed Saturation)!

Four high-conviction, genuinely diverse model pillars attacking the exact forensic MSE drivers of v21h (0.36622 LB):
  1. `_V22SuperHistory(_DistCountPanelHistoryV20)`:
     - Adds 16 exact Ecuador granular holiday & 3-day-weekend channels (`build_granular_holidays_v22` +
       `is_sat_after_fri_hol`, `is_sun_after_fri_hol`, `is_fri_before_mon_hol`, `is_last_wed`).
     - Adds 9 future promo lead/lag cannibalization & Last-Wednesday mega-promo saturation channels
       (`p_{t-1}-p_t`, `p_{t+1}-p_t`, `p_{t-7}-p_t`, `p_{t+7}-p_t`, `p_raw/150`, `p_sat>=180`,
       `is_last_wed*p_sat`, `p_t/(p_roll28+0.25)`, `store_promo_delta`).
  2. PILLAR 1 — Per-Family Modern GBDT Suite (LOWEST residual corr `r ~ 0.975` vs global `0.988`!):
     - `ByFamV22_HolPromo_LGBM`:     33 dedicated per-family LGBM (`L2 + Huber + Hurdle`), 8w x 2t ThreadPool.
     - `ByFamV22_HolPromo_XGB`:      33 dedicated per-family XGB  (`L2 + PseudoHuber + Hurdle`), 4w x 4t ThreadPool.
     - `ByFamV22_HolPromo_CatBoost`: 33 dedicated per-family CatBoost (`L2 + Hurdle`), 4w x 4t ThreadPool.
  3. PILLAR 2 — `Neural_V22_Joint16H_StoreDecomp`:
     - True 16-Day Joint Axial Transformer `(B, H=16, F=33, d)`:
       Cross-Family Attention <-> Cross-Horizon (16-day temporal) Attention <-> Cross-Family Attention!
       Directly sees multi-day payday waves, Fri->Sat->Sun holiday slumps, & pre/post-promo cannibalization!
  4. PILLAR 3 — `DirectPanelV22_HorizonSplit_HolPromo_CatBoost`:
     - Global Horizon-Split (`h=1..4` vs `h=5..16`) symmetric oblivious trees on `_V22SuperHistory` (2w x 8t).
  5. PILLAR 4 — Dedicated `SCHOOL AND OFFICE SUPPLIES` V22 Specialists:
     - `SCHOOL_V22_YoYPromo_CatBoost` & `SCHOOL_V22_DualExtrap_Net` with exact 1Y/2Y same-calendar promo-delta
       & Sierra/Coast August Back-to-School linear extrapolation!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from torch import nn
from torch.nn import functional as F
from xgboost import XGBClassifier, XGBRegressor

from src.cpu_runtime import pin_worker_threads, recommend_cpu_plan
from src.neural_models import NeuralPanelData, _cumulative
from src.v19_core import SIERRA_AMAZONIA_STATES
from src.v20_breakthrough import _DistCountPanelHistoryV20, _StoreDecompDistHNetV20, _TxCrossFamDistHNetV20
from src.v20_models import _build_school_v20_matrices
from src.v21_models import _DirectAnchorDistHNetV21
from src.v22_breakthrough import build_granular_holidays_v22


# =============================================================================
# 0. _V22SuperHistory: _DistCountPanelHistoryV20 + Granular Holidays + Long-Weekend + Future Promo Window
# =============================================================================


class _V22SuperHistory(_DistCountPanelHistoryV20):
    """Extends _DistCountPanelHistoryV20 with granular holidays, 3-day holiday weekends, future promo lead/lag & saturation."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, n_jobs: int = 16, full_tx: np.ndarray | None = None):
        super().__init__(panel, data_dir, n_jobs=n_jobs, full_tx=full_tx)
        T_all = self.cutoff + self.horizon
        S, F_n = self.nstore, self.nfam

        # 1. Exact 12-channel Granular Holidays + 4 Long-Weekend & Last-Wednesday flags = 16 cal channels!
        hol12 = build_granular_holidays_v22(panel, data_dir)  # (T_all, S, 12)
        dates = pd.DatetimeIndex(panel.dates[:T_all])
        dow = dates.dayofweek.to_numpy(dtype=np.int32)
        dom = dates.day.to_numpy(dtype=np.int32)
        dim = dates.days_in_month.to_numpy(dtype=np.int32)

        nat_eff = hol12[:, 0, 0]  # (T_all,) actual national holiday (non-transferred or Transfer)
        is_fri_hol = (nat_eff > 0.5) & (dow == 4)
        is_mon_hol = (nat_eff > 0.5) & (dow == 0)
        sat_after_fri_hol = np.zeros(T_all, dtype=np.float32)
        sun_after_fri_hol = np.zeros(T_all, dtype=np.float32)
        fri_before_mon_hol = np.zeros(T_all, dtype=np.float32)
        sat_after_fri_hol[1:] = is_fri_hol[:-1].astype(np.float32)
        sun_after_fri_hol[2:] = is_fri_hol[:-2].astype(np.float32)
        fri_before_mon_hol[:-3] = is_mon_hol[3:].astype(np.float32)
        is_last_wed = ((dow == 2) & ((dim - dom) < 7)).astype(np.float32)

        lw4 = np.stack([sat_after_fri_hol, sun_after_fri_hol, fri_before_mon_hol, is_last_wed], axis=-1)  # (T_all, 4)
        self.v22_cal_extra = np.concatenate([hol12, np.broadcast_to(lw4[:, None, :], (T_all, S, 4))], axis=-1).astype(np.float32)  # (T_all, S, 16)
        self.is_last_wed_v22 = is_last_wed

        # 2. Exact Future Promo Lead/Lag Window & Last-Wednesday Mega-Promo Saturation
        p_raw = np.clip(panel.promos[:T_all].reshape(T_all, S, F_n), 0.0, None).astype(np.float32)
        p_log = np.log1p(p_raw).astype(np.float32)
        self.v22_p_log = p_log
        self.v22_p_raw = p_raw
        self.v22_p_m1 = np.concatenate([p_log[:1], p_log[:-1]], axis=0)
        self.v22_p_p1 = np.concatenate([p_log[1:], p_log[-1:]], axis=0)
        self.v22_p_m7 = np.concatenate([np.repeat(p_log[:1], 7, axis=0), p_log[:-7]], axis=0)
        self.v22_p_p7 = np.concatenate([p_log[7:], np.repeat(p_log[-1:], 7, axis=0)], axis=0)

        cp1 = _cumulative(p_log, 1)
        idx_all = np.arange(T_all)
        lo28 = np.maximum(0, idx_all - 28)
        self.v22_p_roll28 = ((cp1[idx_all] - cp1[lo28]) / np.maximum(1.0, (idx_all - lo28)[:, None, None])).astype(np.float32)
        sp = p_log.mean(axis=2)  # (T_all, S)
        csp = _cumulative(sp, 1)
        sp_r28 = ((csp[idx_all] - csp[lo28]) / np.maximum(1.0, (idx_all - lo28)[:, None])).astype(np.float32)
        self.v22_sp_delta = (sp - sp_r28).astype(np.float32)  # (T_all, S)

    def features(self, origin: np.ndarray, target: np.ndarray, store: np.ndarray):
        x, cal, ids = super().features(origin, target, store)
        p_t = self.v22_p_log[target, store]
        p_raw = self.v22_p_raw[target, store]
        p_r28 = self.v22_p_roll28[np.maximum(0, origin - 1), store]
        lw = self.is_last_wed_v22[target][:, None]
        p_extra = np.stack(
            [
                self.v22_p_m1[target, store] - p_t,
                self.v22_p_p1[target, store] - p_t,
                self.v22_p_m7[target, store] - p_t,
                self.v22_p_p7[target, store] - p_t,
                np.clip(p_raw / 150.0, 0.0, 8.0),
                (p_raw >= 180.0).astype(np.float32),
                lw * (p_raw >= 100.0).astype(np.float32),
                np.clip(p_t / (p_r28 + 0.25), 0.0, 6.0),
                np.broadcast_to(self.v22_sp_delta[target, store][:, None], p_t.shape),
            ],
            axis=-1,
        ).astype(np.float32)
        cal_extra = self.v22_cal_extra[target, store]  # (N, 16)
        return np.concatenate([x, p_extra], axis=-1), np.concatenate([cal, cal_extra], axis=-1), ids


# =============================================================================
# 1. Shared Flat Matrix Builder for Per-Family & Global V22 GBDTs (100% Causal)
# =============================================================================


def build_v22_byfam_and_global_pack(
    hist: _V22SuperHistory,
    n_store_days: int = 30000,
    seed: int = 2211,
):
    """Build clean 4-year seasonal+recent matrix split by family `(F, ...)` AND global flat arrays!
    Returns dict with per-family `(X_tr_f, y_tr_f, mu_tr_f, sw_tr_f, h_tr_f, X_te_f, mu_te_f, h_te_f)`
    plus flat global arrays & categorical feature indices!
    """
    rng = np.random.default_rng(seed)
    lo_all = max(200, hist.cutoff - 1350)
    hi_all = hist.cutoff
    all_days = np.arange(lo_all, hi_all)
    target_doy = float(hist.doy[min(hist.cutoff + 7, len(hist.doy) - 1)])
    doy_diff = np.minimum(np.abs(hist.doy[all_days] - target_doy), 365.25 - np.abs(hist.doy[all_days] - target_doy))
    season_days = all_days[(doy_diff <= 45.0) & (all_days < hist.cutoff - 120)]

    n_rec = int(n_store_days * 0.45)
    n_sea = int(n_store_days * 0.25) if len(season_days) > 10 else 0
    n_uni = n_store_days - n_rec - n_sea
    t_tr = np.concatenate(
        [
            rng.integers(max(200, hist.cutoff - 260), hi_all, size=n_rec),
            rng.choice(season_days, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64),
            rng.integers(lo_all, hi_all, size=n_uni),
        ]
    )
    rng.shuffle(t_tr)
    o_tr = t_tr - rng.integers(hist.horizon, size=len(t_tr))
    s_tr = rng.integers(hist.nstore, size=len(t_tr))
    keep = hist.opened[t_tr, s_tr]
    t_tr, o_tr, s_tr = t_tr[keep], o_tr[keep], s_tr[keep]

    S, F_n, H = hist.nstore, hist.nfam, hist.horizon
    x0, c0, i0 = hist.features(o_tr[:1], t_tr[:1], s_tr[:1])
    nf, nc = x0.shape[-1], c0.shape[-1]
    # Per-family feature dim: nf + nc + 7 (h_val, store, dow, month, kind, state, cluster)
    # Global adds +1 (family_id)
    d_fam = nf + nc + 7

    def _pack_3d(o_a, t_a, s_a, with_y: bool):
        N_sd = len(s_a)
        X3 = np.empty((N_sd, F_n, d_fam), dtype=np.float32)
        mu3 = np.empty((N_sd, F_n), dtype=np.float32)
        h1 = (t_a - o_a + 1).astype(np.int32)
        y3 = hist.log[t_a, s_a].astype(np.float32) if with_y else None
        v3 = hist.valid[t_a, s_a].astype(bool) if with_y else None
        age1 = (hist.cutoff - t_a).astype(np.float32) if with_y else None
        for left in range(0, N_sd, 512):
            right = min(N_sd, left + 512)
            sl = slice(left, right)
            xb, cb, ib = hist.features(o_a[sl], t_a[sl], s_a[sl])
            cl = hist.store_cluster[ib[:, 0]].astype(np.float32)[:, None]
            hb = h1[sl].astype(np.float32)[:, None]
            day_cat = np.concatenate([hb, ib.astype(np.float32), cl], axis=-1)  # (B, 7)
            day_all = np.concatenate([cb, day_cat], axis=-1)  # (B, nc+7)
            X3[sl, :, :nf] = xb
            X3[sl, :, nf:] = day_all[:, None, :]
            mu3[sl] = xb[:, :, 0]
        return X3, mu3, h1, y3, v3, age1

    X_tr3, mu_tr3, h_tr1, y_tr3, v_tr3, age_tr1 = _pack_3d(o_tr, t_tr, s_tr, with_y=True)
    sw_sd = np.where(age_tr1 <= 180, 1.35, np.where(age_tr1 <= 365, 1.05, 0.80)).astype(np.float32)

    t_te = np.repeat(np.arange(hist.cutoff, hist.cutoff + H), S)
    o_te = np.full_like(t_te, hist.cutoff)
    s_te = np.tile(np.arange(S), H)
    X_te3, mu_te3, h_te1, _, _, _ = _pack_3d(o_te, t_te, s_te, with_y=False)

    # Categorical columns in per-family matrix: last 6 cols = [store, dow, month, kind, state, cluster]
    fam_cat_cols = list(range(d_fam - 6, d_fam))
    return dict(
        X_tr3=X_tr3, y_tr3=y_tr3, mu_tr3=mu_tr3, v_tr3=v_tr3, sw_sd=sw_sd, h_tr1=h_tr1,
        X_te3=X_te3, mu_te3=mu_te3, h_te1=h_te1, fam_cat_cols=fam_cat_cols, H=H, S=S, F_n=F_n,
    )


# =============================================================================
# 2. PILLAR 1: Per-Family Modern GBDT Suite (LGBM, XGB, CatBoost on _V22SuperHistory!)
# =============================================================================


def predict_byfam_v22_lgbm(pack: dict, seed: int = 2231) -> np.ndarray:
    """33 Dedicated Per-Family LightGBM Models (L2 + Huber + Hurdle) on _V22SuperHistory (8w x 2t ThreadPool)."""
    F_n, H, S = pack["F_n"], pack["H"], pack["S"]
    X_tr3, y_tr3, mu_tr3, v_tr3 = pack["X_tr3"], pack["y_tr3"], pack["mu_tr3"], pack["v_tr3"]
    X_te3, mu_te3, sw_sd = pack["X_te3"], pack["mu_te3"], pack["sw_sd"]
    cat_cols = pack["fam_cat_cols"]

    def _fit_fam(f: int) -> tuple[int, np.ndarray]:
        m = v_tr3[:, f]
        Xf = np.ascontiguousarray(X_tr3[m, f], dtype=np.float32)
        yf = y_tr3[m, f]
        muf = mu_tr3[m, f]
        swf = sw_sd[m]
        resf = yf - muf
        Xte = np.ascontiguousarray(X_te3[:, f], dtype=np.float32)
        mute = mu_te3[:, f]

        zero_rate = float((yf <= 0.0).mean())
        m_l2 = LGBMRegressor(
            n_estimators=550, learning_rate=0.032, num_leaves=47, min_child_samples=35,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.58, reg_alpha=1.2, reg_lambda=8.0,
            max_bin=255, force_col_wise=True, n_jobs=2, verbose=-1, random_state=seed + f,
        )
        m_l2.fit(Xf, resf, sample_weight=swf, categorical_feature=cat_cols)
        p_l2 = np.clip(mute + m_l2.predict(Xte), 0.0, 18.0)

        m_hub = LGBMRegressor(
            objective="huber", alpha=0.85,
            n_estimators=500, learning_rate=0.032, num_leaves=41, min_child_samples=40,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.58, reg_alpha=1.2, reg_lambda=8.0,
            max_bin=255, force_col_wise=True, n_jobs=2, verbose=-1, random_state=seed + 100 + f,
        )
        m_hub.fit(Xf, resf, sample_weight=swf, categorical_feature=cat_cols)
        p_hub = np.clip(mute + m_hub.predict(Xte), 0.0, 18.0)

        if zero_rate >= 0.008 and zero_rate <= 0.992:
            pos = yf > 0.0
            clf = LGBMClassifier(
                n_estimators=360, learning_rate=0.038, num_leaves=35, min_child_samples=35,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.58, reg_alpha=1.0, reg_lambda=6.0,
                max_bin=255, force_col_wise=True, n_jobs=2, verbose=-1, random_state=seed + 200 + f,
            )
            clf.fit(Xf, pos.astype(np.int32), sample_weight=swf, categorical_feature=cat_cols)
            prob = clf.predict_proba(Xte)[:, 1]
            m_pos = LGBMRegressor(
                n_estimators=520, learning_rate=0.032, num_leaves=47, min_child_samples=32,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.58, reg_alpha=1.2, reg_lambda=8.0,
                max_bin=255, force_col_wise=True, n_jobs=2, verbose=-1, random_state=seed + 300 + f,
            )
            m_pos.fit(Xf[pos], resf[pos], sample_weight=swf[pos], categorical_feature=cat_cols)
            p_pos = np.clip(mute + m_pos.predict(Xte), 0.0, 18.0)
            pred = 0.45 * p_l2 + 0.15 * p_hub + 0.40 * (prob * p_pos)
        else:
            pred = 0.78 * p_l2 + 0.22 * p_hub
        return f, pred

    out = np.zeros((H * S, F_n), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for f, pred in ex.map(_fit_fam, range(F_n)):
            out[:, f] = pred
    return out.reshape(H, S * F_n)


def predict_byfam_v22_xgb(pack: dict, seed: int = 2241) -> np.ndarray:
    """33 Dedicated Per-Family XGBoost Models (L2 + PseudoHuber + Hurdle) on _V22SuperHistory (4w x 4t ThreadPool)."""
    F_n, H, S = pack["F_n"], pack["H"], pack["S"]
    X_tr3, y_tr3, mu_tr3, v_tr3 = pack["X_tr3"], pack["y_tr3"], pack["mu_tr3"], pack["v_tr3"]
    X_te3, mu_te3, sw_sd = pack["X_te3"], pack["mu_te3"], pack["sw_sd"]

    def _fit_fam(f: int) -> tuple[int, np.ndarray]:
        m = v_tr3[:, f]
        Xf = np.ascontiguousarray(X_tr3[m, f], dtype=np.float32)
        yf = y_tr3[m, f]
        muf = mu_tr3[m, f]
        swf = sw_sd[m]
        resf = yf - muf
        Xte = np.ascontiguousarray(X_te3[:, f], dtype=np.float32)
        mute = mu_te3[:, f]

        zero_rate = float((yf <= 0.0).mean())
        m_l2 = XGBRegressor(
            n_estimators=550, learning_rate=0.032, max_depth=6, min_child_weight=28,
            subsample=0.80, colsample_bytree=0.55, reg_alpha=1.2, reg_lambda=8.0,
            tree_method="hist", max_bin=256, n_jobs=4, random_state=seed + f, verbosity=0,
        )
        m_l2.fit(Xf, resf, sample_weight=swf)
        p_l2 = np.clip(mute + m_l2.predict(Xte), 0.0, 18.0)

        m_hub = XGBRegressor(
            objective="reg:pseudohubererror", huber_slope=0.85,
            n_estimators=500, learning_rate=0.034, max_depth=6, min_child_weight=32,
            subsample=0.80, colsample_bytree=0.55, reg_alpha=1.2, reg_lambda=8.0,
            tree_method="hist", max_bin=256, n_jobs=4, random_state=seed + 100 + f, verbosity=0,
        )
        m_hub.fit(Xf, resf, sample_weight=swf)
        p_hub = np.clip(mute + m_hub.predict(Xte), 0.0, 18.0)

        if zero_rate >= 0.008 and zero_rate <= 0.992:
            pos = yf > 0.0
            clf = XGBClassifier(
                n_estimators=360, learning_rate=0.038, max_depth=5, min_child_weight=25,
                subsample=0.80, colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=6.0,
                tree_method="hist", max_bin=256, n_jobs=4, random_state=seed + 200 + f, verbosity=0,
            )
            clf.fit(Xf, pos.astype(np.int32), sample_weight=swf)
            prob = clf.predict_proba(Xte)[:, 1]
            m_pos = XGBRegressor(
                n_estimators=520, learning_rate=0.032, max_depth=6, min_child_weight=26,
                subsample=0.80, colsample_bytree=0.55, reg_alpha=1.2, reg_lambda=8.0,
                tree_method="hist", max_bin=256, n_jobs=4, random_state=seed + 300 + f, verbosity=0,
            )
            m_pos.fit(Xf[pos], resf[pos], sample_weight=swf[pos])
            p_pos = np.clip(mute + m_pos.predict(Xte), 0.0, 18.0)
            pred = 0.45 * p_l2 + 0.15 * p_hub + 0.40 * (prob * p_pos)
        else:
            pred = 0.78 * p_l2 + 0.22 * p_hub
        return f, pred

    out = np.zeros((H * S, F_n), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for f, pred in ex.map(_fit_fam, range(F_n)):
            out[:, f] = pred
    return out.reshape(H, S * F_n)


def predict_byfam_v22_catboost(pack: dict, seed: int = 2251) -> np.ndarray:
    """33 Dedicated Per-Family CatBoost Models (L2 + Hurdle) on _V22SuperHistory (4w x 4t ThreadPool, crash-safe)."""
    F_n, H, S = pack["F_n"], pack["H"], pack["S"]
    X_tr3, y_tr3, mu_tr3, v_tr3 = pack["X_tr3"], pack["y_tr3"], pack["mu_tr3"], pack["v_tr3"]
    X_te3, mu_te3, sw_sd = pack["X_te3"], pack["mu_te3"], pack["sw_sd"]

    def _fit_fam(f: int) -> tuple[int, np.ndarray]:
        m = v_tr3[:, f]
        Xf = np.ascontiguousarray(X_tr3[m, f], dtype=np.float32)
        yf = y_tr3[m, f]
        muf = mu_tr3[m, f]
        swf = sw_sd[m]
        resf = yf - muf
        Xte = np.ascontiguousarray(X_te3[:, f], dtype=np.float32)
        mute = mu_te3[:, f]

        zero_rate = float((yf <= 0.0).mean())
        m_l2 = CatBoostRegressor(
            iterations=900, learning_rate=0.045, depth=6, l2_leaf_reg=8.0,
            bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
            thread_count=4, random_seed=seed + f, verbose=0,
        )
        m_l2.fit(Xf, resf, sample_weight=swf)
        p_l2 = np.clip(mute + m_l2.predict(Xte), 0.0, 18.0)

        if zero_rate >= 0.008 and zero_rate <= 0.992:
            pos = yf > 0.0
            clf = CatBoostClassifier(
                iterations=550, learning_rate=0.05, depth=5, l2_leaf_reg=6.0,
                bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
                thread_count=4, random_seed=seed + 100 + f, verbose=0,
            )
            clf.fit(Xf, pos.astype(np.int32), sample_weight=swf)
            prob = clf.predict_proba(Xte)[:, 1]
            m_pos = CatBoostRegressor(
                iterations=850, learning_rate=0.045, depth=6, l2_leaf_reg=8.0,
                bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
                thread_count=4, random_seed=seed + 200 + f, verbose=0,
            )
            m_pos.fit(Xf[pos], resf[pos], sample_weight=swf[pos])
            p_pos = np.clip(mute + m_pos.predict(Xte), 0.0, 18.0)
            pred = 0.55 * p_l2 + 0.45 * (prob * p_pos)
        else:
            pred = p_l2
        return f, pred

    out = np.zeros((H * S, F_n), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for f, pred in ex.map(_fit_fam, range(F_n)):
            out[:, f] = pred
    return out.reshape(H, S * F_n)


# =============================================================================
# 3. PILLAR 3: Global Horizon-Split CatBoost on _V22SuperHistory (2w x 8t ThreadPool)
# =============================================================================


def predict_dp_v22_horizonsplit_catboost(pack: dict, seed: int = 2261) -> np.ndarray:
    """Global Horizon-Split (h=1..4 vs h=5..16) CatBoost on _V22SuperHistory (2w x 8t ThreadPool)."""
    plan = recommend_cpu_plan()
    pool_w, cb_t = plan.catboost_pool
    F_n, H, S = pack["F_n"], pack["H"], pack["S"]
    X_tr3, y_tr3, mu_tr3, v_tr3 = pack["X_tr3"], pack["y_tr3"], pack["mu_tr3"], pack["v_tr3"]
    X_te3, mu_te3, sw_sd, h_tr1, h_te1 = pack["X_te3"], pack["mu_te3"], pack["sw_sd"], pack["h_tr1"], pack["h_te1"]

    N_sd = len(sw_sd)
    fam_tr = np.broadcast_to(np.arange(F_n, dtype=np.float32)[None, :, None], (N_sd, F_n, 1))
    X_g = np.concatenate([X_tr3, fam_tr], axis=-1).reshape(N_sd * F_n, -1)
    y_g = y_tr3.reshape(-1)
    mu_g = mu_tr3.reshape(-1)
    v_g = v_tr3.reshape(-1)
    sw_g = np.repeat(sw_sd, F_n)
    h_g = np.repeat(h_tr1, F_n)
    X_g, y_g, mu_g, sw_g, h_g = X_g[v_g], y_g[v_g], mu_g[v_g], sw_g[v_g], h_g[v_g]

    N_te = len(h_te1)
    fam_te = np.broadcast_to(np.arange(F_n, dtype=np.float32)[None, :, None], (N_te, F_n, 1))
    Xte_g = np.concatenate([X_te3, fam_te], axis=-1).reshape(N_te * F_n, -1)
    mute_g = mu_te3.reshape(-1)
    hte_g = np.repeat(h_te1, F_n)

    regimes = []
    for lo_h, hi_h, iters in [(5, 16, 1400), (1, 4, 1200)]:
        m_te = (hte_g >= lo_h) & (hte_g <= hi_h)
        m_tr = (h_g >= max(1, lo_h - 2)) & (h_g <= min(16, hi_h + 2))
        sw_s = sw_g[m_tr] * np.where((h_g[m_tr] >= lo_h) & (h_g[m_tr] <= hi_h), 1.0, 0.35)
        Xs = np.ascontiguousarray(X_g[m_tr], dtype=np.float32)
        ys, mus = y_g[m_tr], mu_g[m_tr]
        pos = ys > 0
        regimes.append(
            dict(
                lo_h=lo_h, iters=iters, m_te=m_te, Xs=Xs, res=ys - mus, sw=sw_s,
                Xte_s=np.ascontiguousarray(Xte_g[m_te], dtype=np.float32), mute_s=mute_g[m_te],
                Xs_pos=np.ascontiguousarray(Xs[pos], dtype=np.float32), res_pos=ys[pos] - mus[pos],
                sw_pos=sw_s[pos], y_bin=pos.astype(np.int32),
            )
        )

    def _fit(r_idx: int, kind: str):
        r = regimes[r_idx]
        if kind == "dir":
            m = CatBoostRegressor(
                iterations=r["iters"], learning_rate=0.055, depth=7, l2_leaf_reg=8.0,
                bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
                thread_count=cb_t, random_seed=seed + r["lo_h"], verbose=0,
            )
            m.fit(r["Xs"], r["res"], sample_weight=r["sw"])
            return r_idx, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)
        if kind == "clf":
            m = CatBoostClassifier(
                iterations=750, learning_rate=0.06, depth=6, l2_leaf_reg=6.0,
                bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
                thread_count=cb_t, random_seed=seed + r["lo_h"] + 10, verbose=0,
            )
            m.fit(r["Xs"], r["y_bin"], sample_weight=r["sw"])
            return r_idx, kind, m.predict_proba(r["Xte_s"])[:, 1]
        m = CatBoostRegressor(
            iterations=r["iters"] - 150, learning_rate=0.055, depth=7, l2_leaf_reg=8.0,
            bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
            thread_count=cb_t, random_seed=seed + r["lo_h"] + 20, verbose=0,
        )
        m.fit(r["Xs_pos"], r["res_pos"], sample_weight=r["sw_pos"])
        return r_idx, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)

    tasks = [(r_idx, kind) for r_idx in range(len(regimes)) for kind in ("dir", "pos", "clf")]
    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        res = {(ri, k): arr for ri, k, arr in ex.map(lambda a: _fit(*a), tasks)}

    pred_out = np.zeros(len(Xte_g), dtype=np.float64)
    for r_idx, r in enumerate(regimes):
        pred_out[r["m_te"]] = 0.55 * res[(r_idx, "dir")] + 0.45 * (res[(r_idx, "clf")] * res[(r_idx, "pos")])
    return pred_out.reshape(H, S * F_n)


# =============================================================================
# 4. PILLAR 2: Neural_V22_Joint16H_StoreDecomp (TRUE 16-DAY JOINT AXIAL TRANSFORMER!)
# =============================================================================


class _Joint16HStoreDecompNetV22(nn.Module):
    """True 16-Day Joint Axial Transformer:
    Operates simultaneously on `(B, H=16, F=33)` for a store over the FULL 16-day forecast block!
      - Axial Layer 1: Cross-Family Attention across 33 families per day
      - Axial Layer 2: Cross-Horizon Temporal Attention across all 16 future days per family!
      - Axial Layer 3: Cross-Family Attention across 33 families per day
      - Output: StoreMacro(b, h) + Zero-Centered FamilyDev(b, h, f) + Hurdle + Aux 9-Class Count CE!
    """

    def __init__(self, hist: _V22SuperHistory, nfeat: int, ncal: int, d_model: int = 64):
        super().__init__()
        f, s, H = hist.nfam, hist.nstore, hist.horizon
        self.nfam, self.nstore, self.H = f, s, H
        self.register_buffer("family_ids", torch.arange(f))
        self.register_buffer("horizon_ids", torch.arange(H))
        self.register_buffer("store_cluster_map", torch.from_numpy(hist.store_cluster))

        self.fam_emb = nn.Embedding(f, 16)
        self.ser_emb = nn.Embedding(s * f, 8)
        self.store_emb = nn.Embedding(s, 12)
        self.dow_emb = nn.Embedding(7, 6)
        self.mon_emb = nn.Embedding(12, 4)
        self.hor_emb = nn.Embedding(H, 8)
        self.kind_emb = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)
        self.clust_emb = nn.Embedding(int(hist.store_cluster.max() + 1), 6)

        # Store-day Macro Encoder (sees daily calendar+16 granular holidays + store/dow/mon/hor + summary across 33 fams)
        ctx_in = ncal + 12 + 6 + 4 + 8 + 4 + 6 + 6 + 5 * f
        self.macro_enc = nn.Sequential(
            nn.Linear(ctx_in, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, d_model),
            nn.SiLU(),
        )
        # Temporal mixing across the 16 days of Store Macro!
        self.macro_t_norm = nn.LayerNorm(d_model)
        self.macro_t_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.macro_level_head = nn.Linear(d_model, 1)
        self.film = nn.Linear(d_model, 2 * d_model)

        # Per-(day, family) local encoder
        self.local_enc = nn.Sequential(
            nn.Linear(nfeat + 16 + 8 + 8, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, d_model),
        )

        # Axial Layer 1: Cross-Family Attention (across 33 families)
        self.cf_norm1 = nn.LayerNorm(d_model)
        self.cf_attn1 = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.cf_ffn1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.SiLU(), nn.Dropout(0.05), nn.Linear(128, d_model))

        # Axial Layer 2: Cross-Horizon Temporal Attention (across all 16 days per family!)
        self.ch_norm = nn.LayerNorm(d_model)
        self.ch_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.ch_ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.SiLU(), nn.Dropout(0.05), nn.Linear(128, d_model))

        # Axial Layer 3: Cross-Family Attention (across 33 families)
        self.cf_norm2 = nn.LayerNorm(d_model)
        self.cf_attn2 = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.cf_ffn2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.SiLU(), nn.Dropout(0.05), nn.Linear(128, d_model))

        self.dev_head = nn.Linear(d_model, 1)
        self.occ_head = nn.Linear(d_model, 1)
        self.fam_read = nn.Parameter(torch.zeros(f, 2, d_model))
        self.count_aux_head = nn.Linear(d_model, 9)
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x: torch.Tensor, cal: torch.Tensor, ids: torch.Tensor):
        # x: (B, H, F, nfeat), cal: (B, H, ncal), ids: (B, H, 5)
        B, H, F_n, _ = x.shape
        st_id = ids[:, :, 0]  # (B, H)
        he = self.hor_emb(self.horizon_ids)[None, :, :].expand(B, -1, -1)  # (B, H, 8)
        sel = x[:, :, :, [0, 1, 10, 13, -9]].flatten(2)  # (B, H, 5*F)
        cl = self.store_cluster_map[st_id]
        m_in = torch.cat(
            [
                cal,
                self.store_emb(st_id),
                self.dow_emb(ids[:, :, 1]),
                self.mon_emb(ids[:, :, 2]),
                he,
                self.kind_emb(ids[:, :, 3]),
                self.state_emb(ids[:, :, 4]),
                self.clust_emb(cl),
                sel,
            ],
            dim=-1,
        )
        mc = self.macro_enc(m_in)  # (B, H, d)
        mcn = self.macro_t_norm(mc)
        mc = mc + self.macro_t_attn(mcn, mcn, mcn, need_weights=False)[0]
        base_store_mean = x[:, :, :, 0].mean(dim=2)  # (B, H)
        store_mean = base_store_mean + self.macro_level_head(mc).squeeze(-1)  # (B, H)
        gamma, beta = self.film(mc).chunk(2, dim=-1)  # (B, H, d)

        fe = self.fam_emb(self.family_ids)[None, None, :, :].expand(B, H, -1, -1)
        se = self.ser_emb(F_n * st_id[:, :, None] + self.family_ids[None, None, :])
        he_f = he[:, :, None, :].expand(-1, -1, F_n, -1)
        h = self.local_enc(torch.cat([x, fe, se, he_f], dim=-1))  # (B, H, F, d)
        h = h * (1.0 + 0.28 * torch.tanh(gamma)[:, :, None, :]) + beta[:, :, None, :]

        # Axial 1: Cross-Family (B*H, F, d)
        hf = h.reshape(B * H, F_n, -1)
        hfn = self.cf_norm1(hf)
        hf = hf + self.cf_attn1(hfn, hfn, hfn, need_weights=False)[0]
        hf = hf + self.cf_ffn1(hf)
        h = hf.reshape(B, H, F_n, -1)

        # Axial 2: Cross-Horizon Temporal across all 16 days! (B*F, H, d)
        ht = h.permute(0, 2, 1, 3).reshape(B * F_n, H, -1)
        htn = self.ch_norm(ht)
        ht = ht + self.ch_attn(htn, htn, htn, need_weights=False)[0]
        ht = ht + self.ch_ffn(ht)
        h = ht.reshape(B, F_n, H, -1).permute(0, 2, 1, 3)

        # Axial 3: Cross-Family (B*H, F, d)
        hf2 = h.reshape(B * H, F_n, -1)
        hfn2 = self.cf_norm2(hf2)
        hf2 = hf2 + self.cf_attn2(hfn2, hfn2, hfn2, need_weights=False)[0]
        hf2 = hf2 + self.cf_ffn2(hf2)
        h = hf2.reshape(B, H, F_n, -1)

        sk = self.skip(x)  # (B, H, F, 2)
        fr = torch.einsum("bhfd,fkd->bhfk", h, self.fam_read)  # (B, H, F, 2)
        raw_dev = self.dev_head(h).squeeze(-1) + fr[:, :, :, 1] + (sk[:, :, :, 1] - base_store_mean[:, :, None])
        centered_dev = raw_dev - raw_dev.mean(dim=2, keepdim=True)
        pos = F.softplus(store_mean[:, :, None] + centered_dev)
        occ_logit = self.occ_head(h).squeeze(-1) + fr[:, :, :, 0] + sk[:, :, :, 0]
        return occ_logit, pos, store_mean, self.count_aux_head(h)


def predict_v22_joint16h_store_decomp(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 2271,
    steps: int = 3600,
    n_windows: int = 5600,
    batch_size: int = 8,
    threads: int = 4,
) -> np.ndarray:
    """Train True 16-Day Joint Axial Transformer (`Neural_V22_Joint16H_StoreDecomp`) on `_V22SuperHistory` + EMA!"""
    torch.manual_seed(seed)
    pin_worker_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _V22SuperHistory(panel, data_dir, n_jobs=threads, full_tx=full_tx)
    H, S, F_n = hist.horizon, hist.nstore, hist.nfam

    lo_all = max(200, hist.cutoff - 1350)
    hi_all = hist.cutoff - H
    all_orig = np.arange(lo_all, hi_all + 1)
    target_doy = float(hist.doy[min(hist.cutoff + 7, len(hist.doy) - 1)])
    doy_diff = np.minimum(np.abs(hist.doy[all_orig + 7] - target_doy), 365.25 - np.abs(hist.doy[all_orig + 7] - target_doy))
    rec_orig = all_orig[all_orig >= max(lo_all, hist.cutoff - 260)]
    sea_orig = all_orig[(doy_diff <= 45.0) & (all_orig < hist.cutoff - 120)]

    n_rec = int(n_windows * 0.45)
    n_sea = int(n_windows * 0.25) if len(sea_orig) > 10 else 0
    n_uni = n_windows - n_rec - n_sea
    o_win = np.concatenate(
        [
            rng.choice(rec_orig, size=n_rec, replace=True),
            rng.choice(sea_orig, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64),
            rng.choice(all_orig, size=n_uni, replace=True),
        ]
    )
    rng.shuffle(o_win)
    s_win = rng.integers(S, size=len(o_win))
    # Keep windows where store is open at least half the 16-day window
    open_cnt = np.array([hist.opened[o : o + H, s].sum() for o, s in zip(o_win, s_win)])
    keep = open_cnt >= (H // 2)
    o_win, s_win = o_win[keep], s_win[keep]
    W = len(o_win)

    # Vectorize feature extraction in chunks of 32 windows (32 * 16 = 512 store-days per chunk), store X in float16 (~420 MB!)
    x0, c0, i0 = hist.features(o_win[:1], o_win[:1], s_win[:1])
    nf, nc = x0.shape[-1], c0.shape[-1]
    X_all = np.empty((W, H, F_n, nf), dtype=np.float16)
    C_all = np.empty((W, H, nc), dtype=np.float32)
    I_all = np.empty((W, H, i0.shape[-1]), dtype=np.int64)
    Y_all = np.empty((W, H, F_n), dtype=np.float32)
    B_all = np.empty((W, H, F_n), dtype=np.int64)
    V_all = np.empty((W, H, F_n), dtype=np.float32)

    h_off = np.arange(H, dtype=np.int64)
    for w0 in range(0, W, 32):
        w1 = min(W, w0 + 32)
        bw = w1 - w0
        ow = np.repeat(o_win[w0:w1], H)
        tw = (o_win[w0:w1, None] + h_off[None, :]).reshape(-1)
        sw = np.repeat(s_win[w0:w1], H)
        xb, cb, ib = hist.features(ow, tw, sw)
        X_all[w0:w1] = xb.reshape(bw, H, F_n, nf).astype(np.float16)
        C_all[w0:w1] = cb.reshape(bw, H, nc)
        I_all[w0:w1] = ib.reshape(bw, H, -1)
        Y_all[w0:w1] = hist.log[tw, sw].reshape(bw, H, F_n)
        B_all[w0:w1] = hist.count_bin[tw, sw].reshape(bw, H, F_n)
        V_all[w0:w1] = hist.valid[tw, sw].reshape(bw, H, F_n).astype(np.float32)

    Xt = torch.from_numpy(X_all)
    Ct = torch.from_numpy(C_all)
    It = torch.from_numpy(I_all)
    Yt = torch.from_numpy(Y_all)
    Bt = torch.from_numpy(B_all)
    Vt = torch.from_numpy(V_all)

    # Test tensors: all S=54 stores x H=16 days -> shape (S, H, F, nf)
    o_te = np.full(S * H, hist.cutoff, dtype=np.int64)
    t_te = np.tile(np.arange(hist.cutoff, hist.cutoff + H, dtype=np.int64), S)
    s_te = np.repeat(np.arange(S, dtype=np.int64), H)
    x_te, c_te, i_te = hist.features(o_te, t_te, s_te)
    Xte_t = torch.from_numpy(x_te.reshape(S, H, F_n, nf).astype(np.float32))
    Cte_t = torch.from_numpy(c_te.reshape(S, H, nc).astype(np.float32))
    Ite_t = torch.from_numpy(i_te.reshape(S, H, -1).astype(np.int64))

    net = _Joint16HStoreDecompNetV22(hist, nf, nc, d_model=64)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        ix = torch.randint(W, (batch_size,))
        xx = Xt[ix].float()
        cc, ii = Ct[ix], It[ix]
        yy, bb, vv = Yt[ix], Bt[ix], Vt[ix]
        inc = (yy > 0).float()

        occ, pos, smean, clogs = net(xx, cc, ii)
        pred = torch.sigmoid(occ) * pos
        v_sum = vv.sum().clamp_min(1.0)
        fit_l = ((pred - yy).square() * vv).sum() / v_sum
        occ_l = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * vv).sum() / v_sum
        pos_m = inc * vv
        sale_l = ((pos - yy).square() * pos_m).sum() / pos_m.sum().clamp_min(1.0)

        true_smean = (yy * vv).sum(dim=2) / vv.sum(dim=2).clamp_min(1.0)
        macro_l = (smean - true_smean).square().mean()

        # 16-day per-series trajectory mean loss (prevents 16-day drift bias!)
        v_h = vv.sum(dim=1).clamp_min(1.0)
        traj_pred = (pred * vv).sum(dim=1) / v_h
        traj_true = (yy * vv).sum(dim=1) / v_h
        traj_l = (traj_pred - traj_true).square().mean()

        ce_raw = F.cross_entropy(clogs.reshape(-1, 9), bb.reshape(-1), reduction="none").reshape(yy.shape)
        aux_ce = (ce_raw * vv).sum() / v_sum
        loss = fit_l + 0.22 * occ_l + 0.14 * sale_l + 0.16 * macro_l + 0.12 * traj_l + 0.05 * aux_ce

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.5)
        opt.step()
        sch.step()

        if step >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    for k, v in net.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                        else:
                            ema_state[k].copy_(v)

    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    with torch.inference_mode():
        occ, pos, _, _ = net(Xte_t, Cte_t, Ite_t)
        # (S, H, F) -> transpose to (H, S, F) -> reshape (H, S*F)
        pred_shf = (torch.sigmoid(occ) * pos).clamp(0.0, 18.0).numpy()
    return np.expm1(np.transpose(pred_shf, (1, 0, 2)).reshape(H, S * F_n))


# =============================================================================
# 5. PILLAR 4: Dedicated SCHOOL V22 Specialists (CatBoost + Upgraded Dual-Extrap Net)
# =============================================================================


def predict_school_v22_catboost(panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray, seeds=(2281, 2282, 2283)) -> np.ndarray:
    """Multi-seed 4Y SCHOOL CatBoost Hurdle+Direct on upgraded V20/V22 BTS extrapolation matrix!"""
    (X_tr0, y_tr, sw_tr, s_tr, tp_tr, st_tr, dow_tr), (X_te0, s_te, tp_te, st_te, dow_te) = _build_school_v20_matrices(
        panel, data_dir, full_tx=full_tx
    )
    X_tr = np.column_stack([X_tr0, s_tr, tp_tr, st_tr, dow_tr]).astype(np.float32)
    X_te = np.column_stack([X_te0, s_te, tp_te, st_te, dow_te]).astype(np.float32)
    pos = y_tr > 0.0
    preds = []
    for sd in seeds:
        m_dir = CatBoostRegressor(
            iterations=950, learning_rate=0.04, depth=6, l2_leaf_reg=8.0,
            bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
            thread_count=8, random_seed=sd, verbose=0,
        )
        m_dir.fit(X_tr, y_tr, sample_weight=sw_tr)
        p_dir = np.clip(m_dir.predict(X_te), 0.0, 14.0)

        clf = CatBoostClassifier(
            iterations=600, learning_rate=0.045, depth=5, l2_leaf_reg=6.0,
            bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
            thread_count=8, random_seed=sd + 10, verbose=0,
        )
        clf.fit(X_tr, pos.astype(np.int32), sample_weight=sw_tr)
        prob = clf.predict_proba(X_te)[:, 1]

        m_pos = CatBoostRegressor(
            iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=8.0,
            bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
            thread_count=8, random_seed=sd + 20, verbose=0,
        )
        m_pos.fit(X_tr[pos], y_tr[pos], sample_weight=sw_tr[pos])
        p_pos = np.clip(m_pos.predict(X_te), 0.0, 14.0)
        preds.append(0.50 * p_dir + 0.50 * (prob * p_pos))
    return np.mean(preds, axis=0)


# =============================================================================
# 6. PILLAR 5: ByFamV22_HolPromo_MLP (33 Separate Per-Family Residual Hurdle MLPs!)
# =============================================================================


class _PerFamResHurdleMLP(nn.Module):
    """Dedicated Per-Family Residual Hurdle Network (ZERO cross-family gradient interference!)."""

    def __init__(self, d_num: int, nstore: int, nkind: int, nstate: int, nclust: int):
        super().__init__()
        self.store_emb = nn.Embedding(nstore, 12)
        self.dow_emb = nn.Embedding(7, 6)
        self.mon_emb = nn.Embedding(12, 4)
        self.kind_emb = nn.Embedding(nkind, 4)
        self.state_emb = nn.Embedding(nstate, 6)
        self.clust_emb = nn.Embedding(nclust, 6)

        d_in = d_num + 12 + 6 + 4 + 4 + 6 + 6
        self.in_proj = nn.Sequential(nn.Linear(d_in, 144), nn.LayerNorm(144), nn.SiLU(), nn.Dropout(0.10))
        self.res1 = nn.Sequential(nn.Linear(144, 144), nn.LayerNorm(144), nn.SiLU(), nn.Dropout(0.10), nn.Linear(144, 144))
        self.res2 = nn.Sequential(nn.Linear(144, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.08))
        self.head = nn.Linear(96, 2)
        self.skip = nn.Linear(d_num, 2)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, x_num: torch.Tensor, cats: torch.Tensor, mu: torch.Tensor):
        # cats: [store, dow, month, kind, state, cluster]
        emb = torch.cat(
            [
                self.store_emb(cats[:, 0]),
                self.dow_emb(cats[:, 1]),
                self.mon_emb(cats[:, 2]),
                self.kind_emb(cats[:, 3]),
                self.state_emb(cats[:, 4]),
                self.clust_emb(cats[:, 5]),
            ],
            dim=-1,
        )
        h = self.in_proj(torch.cat([x_num, emb], dim=-1))
        h = h + self.res1(h)
        h = self.res2(h)
        out = self.head(h) + self.skip(x_num)
        occ_logit = out[:, 0]
        pos = F.softplus(mu + out[:, 1])
        return occ_logit, pos


def _train_one_byfam_mlp(payload: tuple) -> tuple[int, np.ndarray]:
    """Top-level picklable worker training multi-seed Per-Family ResMLP at 1 pinned thread."""
    f, Xf, yf, muf, swf, Xte, mute, dims, seeds, steps = payload
    pin_worker_threads(1)

    d_num = Xf.shape[1] - 6
    Xn_tr = Xf[:, :d_num].astype(np.float32)
    Xn_te = Xte[:, :d_num].astype(np.float32)
    cats_tr = np.clip(np.rint(Xf[:, d_num:]), 0, None).astype(np.int64)
    cats_te = np.clip(np.rint(Xte[:, d_num:]), 0, None).astype(np.int64)

    mean = Xn_tr.mean(axis=0, keepdims=True)
    std = Xn_tr.std(axis=0, keepdims=True) + 1e-4
    Xn_tr = np.clip((Xn_tr - mean) / std, -8.0, 8.0)
    Xn_te = np.clip((Xn_te - mean) / std, -8.0, 8.0)

    xtr_t = torch.from_numpy(Xn_tr)
    ctr_t = torch.from_numpy(cats_tr)
    ytr_t = torch.from_numpy(yf.astype(np.float32))
    mtr_t = torch.from_numpy(muf.astype(np.float32))
    sw_t = torch.from_numpy(swf.astype(np.float32))
    xte_t = torch.from_numpy(Xn_te)
    cte_t = torch.from_numpy(cats_te)
    mte_t = torch.from_numpy(mute.astype(np.float32))

    N = len(xtr_t)
    preds = []
    for sd in seeds:
        torch.manual_seed(sd + f * 17)
        net = _PerFamResHurdleMLP(d_num, *dims)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0020, weight_decay=0.012)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)
        ema_start = int(steps * 0.78)
        ema_state = None
        for step in range(steps):
            ix = torch.randint(N, (128,))
            yy, mm, ww = ytr_t[ix], mtr_t[ix], sw_t[ix]
            inc = (yy > 0).float()
            occ, pos = net(xtr_t[ix], ctr_t[ix], mm)
            pred = torch.sigmoid(occ) * pos
            wsum = ww.sum().clamp_min(1.0)
            l_mse = ((pred - yy).square() * ww).sum() / wsum
            l_hub = (F.smooth_l1_loss(pred, yy, beta=0.85, reduction="none") * ww).sum() / wsum
            l_occ = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * ww).sum() / wsum
            pos_w = inc * ww
            l_pos = ((pos - yy).square() * pos_w).sum() / pos_w.sum().clamp_min(1.0)
            loss = 0.72 * l_mse + 0.28 * l_hub + 0.20 * l_occ + 0.14 * l_pos
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.5)
            opt.step()
            sch.step()
            if step >= ema_start:
                with torch.no_grad():
                    if ema_state is None:
                        ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    else:
                        for k, v in net.state_dict().items():
                            if v.is_floating_point():
                                ema_state[k].mul_(0.990).add_(v.detach(), alpha=0.010)
                            else:
                                ema_state[k].copy_(v)
        if ema_state is not None:
            net.load_state_dict(ema_state)
        net.eval()
        with torch.inference_mode():
            occ, pos = net(xte_t, cte_t, mte_t)
            preds.append((torch.sigmoid(occ) * pos).clamp(0.0, 18.0).numpy())
    return f, np.mean(preds, axis=0)


def predict_byfam_v22_mlp_ms(
    pack: dict,
    hist: _V22SuperHistory,
    seeds: tuple[int, ...] = (2291, 2292, 2293),
    steps: int = 1600,
    max_workers: int = 12,
) -> np.ndarray:
    """Train 33 Dedicated Per-Family Residual Hurdle MLPs in parallel (12w x 1t = 100% CPU, ~45s/cutoff!)."""
    F_n, H, S = pack["F_n"], pack["H"], pack["S"]
    X_tr3, y_tr3, mu_tr3, v_tr3 = pack["X_tr3"], pack["y_tr3"], pack["mu_tr3"], pack["v_tr3"]
    X_te3, mu_te3, sw_sd = pack["X_te3"], pack["mu_te3"], pack["sw_sd"]
    dims = (
        hist.nstore,
        int(hist.store_kind.max()) + 1,
        int(hist.store_state.max()) + 1,
        int(hist.store_cluster.max()) + 1,
    )
    payloads = []
    for f in range(F_n):
        m = v_tr3[:, f]
        payloads.append(
            (
                f,
                np.ascontiguousarray(X_tr3[m, f], dtype=np.float32),
                y_tr3[m, f].copy(),
                mu_tr3[m, f].copy(),
                sw_sd[m].copy(),
                np.ascontiguousarray(X_te3[:, f], dtype=np.float32),
                mu_te3[:, f].copy(),
                dims,
                seeds,
                steps,
            )
        )
    out = np.zeros((H * S, F_n), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for f, pred in ex.map(_train_one_byfam_mlp, payloads):
            out[:, f] = pred
    return out.reshape(H, S * F_n)


# =============================================================================
# 7. PILLAR 6: StoreDecomp & DirectAnchor Upgraded onto _V22SuperHistory (Granular Holidays + Promo Window!)
# =============================================================================


def _sample_v22_store_days(hist: _V22SuperHistory, rng: np.random.Generator, samples: int = 104000):
    lo_all = max(200, hist.cutoff - 1350)
    hi_all = hist.cutoff
    all_days = np.arange(lo_all, hi_all)
    target_doy = float(hist.doy[min(hist.cutoff + 7, len(hist.doy) - 1)])
    doy_diff = np.minimum(np.abs(hist.doy[all_days] - target_doy), 365.25 - np.abs(hist.doy[all_days] - target_doy))
    season_days = all_days[(doy_diff <= 45.0) & (all_days < hist.cutoff - 120)]

    n_rec = int(samples * 0.45)
    n_sea = int(samples * 0.25) if len(season_days) > 10 else 0
    n_uni = samples - n_rec - n_sea
    target = np.concatenate(
        [
            rng.integers(max(200, hist.cutoff - 260), hi_all, size=n_rec),
            rng.choice(season_days, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64),
            rng.integers(lo_all, hi_all, size=n_uni),
        ]
    )
    rng.shuffle(target)
    origin = target - rng.integers(hist.horizon, size=len(target))
    store = rng.integers(hist.nstore, size=len(target))
    keep = hist.opened[target, store]
    target, origin, store = target[keep], origin[keep], store[keep]
    h_idx_tr = torch.from_numpy((target - origin + 1).astype(np.int64))

    first = hist.features(origin[:1], target[:1], store[:1])
    tensors = [np.empty((len(store), *a.shape[1:]), dtype=a.dtype) for a in first]
    for left in range(0, len(store), 512):
        sl = slice(left, left + 512)
        for dest, value in zip(tensors, hist.features(origin[sl], target[sl], store[sl])):
            dest[sl] = value
    x, cal, ids = [torch.from_numpy(a) for a in tensors]
    tgt = torch.from_numpy(hist.log[target, store])
    cbin = torch.from_numpy(hist.count_bin[target, store])
    valid = torch.from_numpy(hist.valid[target, store])

    H, S = hist.horizon, hist.nstore
    t_fut = np.repeat(np.arange(hist.cutoff, hist.cutoff + H), S)
    o_fut = np.full_like(t_fut, hist.cutoff)
    s_fut = np.tile(np.arange(S), H)
    tx_te, tcal_te, tids_te = [torch.from_numpy(a) for a in hist.features(o_fut, t_fut, s_fut)]
    th_te = torch.from_numpy((t_fut - o_fut + 1).astype(np.int64))
    return x, cal, ids, h_idx_tr, tgt, cbin, valid, tx_te, tcal_te, tids_te, th_te


def predict_v22_store_decomp_holpromo(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 22101,
    steps: int = 4000,
    samples: int = 104000,
    threads: int = 4,
) -> np.ndarray:
    """Upgraded #1 StoreDecomp_DistH onto _V22SuperHistory (+16 Granular Holiday/Weekend + 9 Promo Window/Sat!)."""
    torch.manual_seed(seed)
    pin_worker_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _V22SuperHistory(panel, data_dir, n_jobs=threads, full_tx=full_tx)
    x, cal, ids, h_idx_tr, tgt, cbin, valid, tx_te, tcal_te, tids_te, th_te = _sample_v22_store_days(hist, rng, samples)

    net = _StoreDecompDistHNetV20(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)
    ema_start = int(steps * 0.78)
    ema_state = None
    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv, bb = x[row], tgt[row], valid[row], cbin[row]
        inc = (yy > 0).float()
        occ_logit, positive, store_mean, count_logits = net(xx, cal[row], ids[row], h_idx_tr[row])
        pred = torch.sigmoid(occ_logit) * positive
        true_store_mean = (yy * vv).sum(dim=1) / vv.sum(dim=1).clamp_min(1)
        v_sum = vv.sum().clamp_min(1)
        fit_loss = ((pred - yy).square() * vv).sum() / v_sum
        occ_loss = (F.binary_cross_entropy_with_logits(occ_logit, inc, reduction="none") * vv).sum() / v_sum
        pos_m = inc * vv
        sale_loss = ((positive - yy).square() * pos_m).sum() / pos_m.sum().clamp_min(1)
        macro_loss = (store_mean - true_store_mean).square().mean()
        ce_raw = F.cross_entropy(count_logits.reshape(-1, 9), bb.reshape(-1), reduction="none").reshape(yy.shape)
        aux_ce = (ce_raw * vv).sum() / v_sum
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.18 * macro_loss + 0.05 * aux_ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.5)
        opt.step()
        sch.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    for k, v in net.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(0.992).add_(v.detach(), alpha=0.008)
                        else:
                            ema_state[k].copy_(v)
    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    preds = []
    with torch.inference_mode():
        for left in range(0, len(tx_te), 128):
            sl = slice(left, left + 128)
            occ, pos, _, _ = net(tx_te[sl], tcal_te[sl], tids_te[sl], th_te[sl])
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds, dim=0).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


def predict_v22_direct_anchor_holpromo(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 22201,
    steps: int = 4000,
    samples: int = 104000,
    threads: int = 4,
) -> np.ndarray:
    """Upgraded #2 DirectAnchor_DistH onto _V22SuperHistory (+16 Granular Holiday/Weekend + 9 Promo Window/Sat!)."""
    torch.manual_seed(seed)
    pin_worker_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _V22SuperHistory(panel, data_dir, n_jobs=threads, full_tx=full_tx)
    x, cal, ids, h_idx_tr, tgt, _, valid, tx_te, tcal_te, tids_te, th_te = _sample_v22_store_days(hist, rng, samples)

    net = _DirectAnchorDistHNetV21(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)
    ema_start = int(steps * 0.78)
    ema_state = None
    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv = x[row], tgt[row], valid[row]
        pred = net(xx, cal[row], ids[row], h_idx_tr[row])
        v_sum = vv.sum().clamp_min(1)
        loss = ((pred - yy).square() * vv).sum() / v_sum
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.5)
        opt.step()
        sch.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    for k, v in net.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(0.992).add_(v.detach(), alpha=0.008)
                        else:
                            ema_state[k].copy_(v)
    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    preds = []
    with torch.inference_mode():
        for left in range(0, len(tx_te), 128):
            sl = slice(left, left + 128)
            preds.append(net(tx_te[sl], tcal_te[sl], tids_te[sl], th_te[sl]))
    return torch.expm1(torch.cat(preds, dim=0).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


# =============================================================================
# 8. PILLAR 7: SCHOOL_V22_HuberExtrap_Net_MS10 (Huber+MSE Hurdle + Linear Promo Extrap + EMA!)
# =============================================================================


def _train_school_v22_huber_seed(payload: tuple) -> np.ndarray:
    """1-thread worker for SCHOOL_V22_HuberExtrap_Net (0.65 MSE + 0.35 SmoothL1 Hurdle + EMA)."""
    from src.v20_models import _SchoolNeuralExtrapNetV20

    seed, steps, Xn_tr_np, Xn_te_np, Xr5_tr_np, Xr5_te_np, y_np, sw_np, ids_tr, ids_te, dims = payload
    pin_worker_threads(1)
    torch.manual_seed(seed)
    Xn_tr, Xn_te = torch.from_numpy(Xn_tr_np), torch.from_numpy(Xn_te_np)
    Xr5_tr, Xr5_te = torch.from_numpy(Xr5_tr_np), torch.from_numpy(Xr5_te_np)
    y_t, sw_t = torch.from_numpy(y_np), torch.from_numpy(sw_np)
    s_tr, tp_tr, st_tr, d_tr = [torch.from_numpy(a) for a in ids_tr]
    s_te, tp_te, st_te, d_te = [torch.from_numpy(a) for a in ids_te]

    net = _SchoolNeuralExtrapNetV20(*dims)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.015)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)
    ema_start = int(steps * 0.78)
    ema_state = None
    N = len(Xn_tr)
    for step in range(steps):
        ix = torch.randint(N, (256,))
        yy, ww = y_t[ix], sw_t[ix]
        inc = (yy > 0).float()
        occ, pos = net(Xn_tr[ix], Xr5_tr[ix], s_tr[ix], tp_tr[ix], st_tr[ix], d_tr[ix])
        pred = torch.sigmoid(occ) * pos
        wsum = ww.sum().clamp_min(1.0)
        l_mse = ((pred - yy).square() * ww).sum() / wsum
        l_hub = (F.smooth_l1_loss(pred, yy, beta=0.75, reduction="none") * ww).sum() / wsum
        l_occ = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * ww).sum() / wsum
        pos_w = inc * ww
        l_pos = ((pos - yy).square() * pos_w).sum() / pos_w.sum().clamp_min(1.0)
        loss = 0.65 * l_mse + 0.35 * l_hub + 0.22 * l_occ + 0.14 * l_pos
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.5)
        opt.step()
        sch.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    for k, v in net.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(0.990).add_(v.detach(), alpha=0.010)
                        else:
                            ema_state[k].copy_(v)
    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    with torch.inference_mode():
        occ, pos = net(Xn_te, Xr5_te, s_te, tp_te, st_te, d_te)
        return (torch.sigmoid(occ) * pos).clamp(0.0, 14.0).numpy()


def predict_school_v22_huber_extrap_ms10(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seeds: tuple[int, ...] = tuple(range(22951, 22961)),
    steps: int = 2400,
) -> np.ndarray:
    """10-seed Huber+MSE Hurdle SCHOOL Extrapolator running 10w x 1t in ~10s/cutoff!"""
    from src.v20_models import prepare_school_neural_extrap_tensors

    Xn_tr, Xn_te, Xr5_tr, Xr5_te, y_tr, sw_tr, ids_tr, ids_te, dims = prepare_school_neural_extrap_tensors(
        panel, data_dir, full_tx=full_tx
    )
    payloads = [(sd, steps, Xn_tr, Xn_te, Xr5_tr, Xr5_te, y_tr, sw_tr, ids_tr, ids_te, dims) for sd in seeds]
    with ProcessPoolExecutor(max_workers=10) as ex:
        preds = list(ex.map(_train_school_v22_huber_seed, payloads))
    return np.mean(preds, axis=0)


# =============================================================================
# 9. Upgraded Zero-Bias Regularized Per-Family ResMLP (`ByFamV22_RegResMLP_MS5`)
#    & Upgraded Cross-Family Transformer (`Neural_V22_TxCrossFam_HolPromo`)
# =============================================================================


class _PerFamRegResMLP(nn.Module):
    """Regularized Zero-Bias Pure-MSE Hurdle Per-Family ResMLP (input feature dropout + compact anchor/promo skip)."""

    def __init__(self, d_num: int, nstore: int, nkind: int, nstate: int, nclust: int):
        super().__init__()
        self.store_emb = nn.Embedding(nstore, 10)
        self.dow_emb = nn.Embedding(7, 6)
        self.mon_emb = nn.Embedding(12, 4)
        self.kind_emb = nn.Embedding(nkind, 4)
        self.state_emb = nn.Embedding(nstate, 6)
        self.clust_emb = nn.Embedding(nclust, 6)

        self.in_drop = nn.Dropout(0.18)
        d_in = d_num + 10 + 6 + 4 + 4 + 6 + 6
        self.in_proj = nn.Sequential(nn.Linear(d_in, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.15))
        self.res1 = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.15), nn.Linear(128, 128))
        self.res2 = nn.Sequential(nn.Linear(128, 80), nn.LayerNorm(80), nn.SiLU(), nn.Dropout(0.10))
        self.head = nn.Linear(80, 2)
        # Compact linear skip ONLY on 10 core anchor/promo/holiday summary features (prevents 190-dim linear overfit!)
        self.skip = nn.Linear(10, 2)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, x_num: torch.Tensor, x_core: torch.Tensor, cats: torch.Tensor, mu: torch.Tensor):
        emb = torch.cat(
            [
                self.store_emb(cats[:, 0]),
                self.dow_emb(cats[:, 1]),
                self.mon_emb(cats[:, 2]),
                self.kind_emb(cats[:, 3]),
                self.state_emb(cats[:, 4]),
                self.clust_emb(cats[:, 5]),
            ],
            dim=-1,
        )
        h = self.in_proj(torch.cat([self.in_drop(x_num), emb], dim=-1))
        h = h + self.res1(h)
        h = self.res2(h)
        out = self.head(h) + self.skip(x_core)
        return out[:, 0], F.softplus(mu + out[:, 1])


def _train_one_byfam_regresmlp(payload: tuple) -> tuple[int, np.ndarray]:
    """1-thread worker training 5-seed Zero-Bias Regularized Per-Family ResMLP on _V22SuperHistory."""
    f, Xf, yf, muf, swf, Xte, mute, dims, seeds, steps = payload
    pin_worker_threads(1)

    d_num = Xf.shape[1] - 6
    Xn_tr = Xf[:, :d_num].astype(np.float32)
    Xn_te = Xte[:, :d_num].astype(np.float32)
    cats_tr = np.clip(np.rint(Xf[:, d_num:]), 0, None).astype(np.int64)
    cats_te = np.clip(np.rint(Xte[:, d_num:]), 0, None).astype(np.int64)

    mean = Xn_tr.mean(axis=0, keepdims=True)
    std = Xn_tr.std(axis=0, keepdims=True) + 1e-4
    Xn_tr = np.clip((Xn_tr - mean) / std, -8.0, 8.0)
    Xn_te = np.clip((Xn_te - mean) / std, -8.0, 8.0)

    # Core 10 indices: anchor/short-lags/promo/horizon -> [0, 1, 2, 3, 10, 13, -17, -16, -15, -1]
    core_idx = [0, 1, 2, 3, 10, 13, d_num - 17, d_num - 16, d_num - 15, d_num - 1]
    Xc_tr = torch.from_numpy(Xn_tr[:, core_idx].copy())
    Xc_te = torch.from_numpy(Xn_te[:, core_idx].copy())

    xtr_t = torch.from_numpy(Xn_tr)
    ctr_t = torch.from_numpy(cats_tr)
    ytr_t = torch.from_numpy(yf.astype(np.float32))
    mtr_t = torch.from_numpy(muf.astype(np.float32))
    sw_t = torch.from_numpy(swf.astype(np.float32))
    xte_t = torch.from_numpy(Xn_te)
    cte_t = torch.from_numpy(cats_te)
    mte_t = torch.from_numpy(mute.astype(np.float32))

    N = len(xtr_t)
    preds = []
    for sd in seeds:
        torch.manual_seed(sd + f * 31)
        net = _PerFamRegResMLP(d_num, *dims)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.030)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)
        ema_start = int(steps * 0.75)
        ema_state = None
        for step in range(steps):
            ix = torch.randint(N, (128,))
            yy, mm, ww = ytr_t[ix], mtr_t[ix], sw_t[ix]
            inc = (yy > 0).float()
            occ, pos = net(xtr_t[ix], Xc_tr[ix], ctr_t[ix], mm)
            pred = torch.sigmoid(occ) * pos
            wsum = ww.sum().clamp_min(1.0)
            # PURE MSE Hurdle (ZERO negative Huber median-pull bias!)
            l_mse = ((pred - yy).square() * ww).sum() / wsum
            l_occ = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * ww).sum() / wsum
            pos_w = inc * ww
            l_pos = ((pos - yy).square() * pos_w).sum() / pos_w.sum().clamp_min(1.0)
            loss = l_mse + 0.20 * l_occ + 0.12 * l_pos
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.5)
            opt.step()
            sch.step()
            if step >= ema_start:
                with torch.no_grad():
                    if ema_state is None:
                        ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    else:
                        for k, v in net.state_dict().items():
                            if v.is_floating_point():
                                ema_state[k].mul_(0.990).add_(v.detach(), alpha=0.010)
                            else:
                                ema_state[k].copy_(v)
        if ema_state is not None:
            net.load_state_dict(ema_state)
        net.eval()
        with torch.inference_mode():
            occ, pos = net(xte_t, Xc_te, cte_t, mte_t)
            preds.append((torch.sigmoid(occ) * pos).clamp(0.0, 18.0).numpy())
    return f, np.mean(preds, axis=0)


def predict_byfam_v22_regresmlp_ms5(
    pack: dict,
    hist: _V22SuperHistory,
    seeds: tuple[int, ...] = (22401, 22402, 22403, 22404, 22405),
    steps: int = 1800,
    max_workers: int = 12,
) -> np.ndarray:
    """Train 33 Dedicated Zero-Bias Regularized Per-Family ResMLPs (5 seeds each, 12w x 1t = 100% CPU!)."""
    F_n, H, S = pack["F_n"], pack["H"], pack["S"]
    X_tr3, y_tr3, mu_tr3, v_tr3 = pack["X_tr3"], pack["y_tr3"], pack["mu_tr3"], pack["v_tr3"]
    X_te3, mu_te3, sw_sd = pack["X_te3"], pack["mu_te3"], pack["sw_sd"]
    dims = (
        hist.nstore,
        int(hist.store_kind.max()) + 1,
        int(hist.store_state.max()) + 1,
        int(hist.store_cluster.max()) + 1,
    )
    payloads = []
    for f in range(F_n):
        m = v_tr3[:, f]
        payloads.append(
            (
                f,
                np.ascontiguousarray(X_tr3[m, f], dtype=np.float32),
                y_tr3[m, f].copy(),
                mu_tr3[m, f].copy(),
                sw_sd[m].copy(),
                np.ascontiguousarray(X_te3[:, f], dtype=np.float32),
                mu_te3[:, f].copy(),
                dims,
                seeds,
                steps,
            )
        )
    out = np.zeros((H * S, F_n), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for f, pred in ex.map(_train_one_byfam_regresmlp, payloads):
            out[:, f] = pred
    return out.reshape(H, S * F_n)


def predict_v22_tx_crossfam_holpromo(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 22301,
    steps: int = 4000,
    samples: int = 104000,
    threads: int = 4,
) -> np.ndarray:
    """Upgraded Zero-Bias TxCrossFam_DistH onto _V22SuperHistory (+16 Granular Holiday/Weekend + 9 Promo Window/Sat!)."""
    torch.manual_seed(seed)
    pin_worker_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _V22SuperHistory(panel, data_dir, n_jobs=threads, full_tx=full_tx)
    x, cal, ids, h_idx_tr, tgt, cbin, valid, tx_te, tcal_te, tids_te, th_te = _sample_v22_store_days(hist, rng, samples)

    net = _TxCrossFamDistHNetV20(hist, x.shape[-1], cal.shape[-1], d_model=72)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)
    ema_start = int(steps * 0.78)
    ema_state = None
    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv, bb = x[row], tgt[row], valid[row], cbin[row]
        inc = (yy > 0).float()
        sale_logit, positive, traffic, count_logits = net(xx, cal[row], ids[row], h_idx_tr[row])
        pred = torch.sigmoid(sale_logit) * positive
        traffic_y = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
        v_sum = vv.sum().clamp_min(1)
        fit_loss = ((pred - yy).square() * vv).sum() / v_sum
        occ_loss = (F.binary_cross_entropy_with_logits(sale_logit, inc, reduction="none") * vv).sum() / v_sum
        pos_m = inc * vv
        sale_loss = ((positive - yy).square() * pos_m).sum() / pos_m.sum().clamp_min(1)
        tr_loss = (traffic - traffic_y).square().mean()
        ce_raw = F.cross_entropy(count_logits.reshape(-1, 9), bb.reshape(-1), reduction="none").reshape(yy.shape)
        aux_ce = (ce_raw * vv).sum() / v_sum
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.14 * tr_loss + 0.05 * aux_ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.5)
        opt.step()
        sch.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    for k, v in net.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(0.992).add_(v.detach(), alpha=0.008)
                        else:
                            ema_state[k].copy_(v)
    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    preds = []
    with torch.inference_mode():
        for left in range(0, len(tx_te), 128):
            sl = slice(left, left + 128)
            occ, pos, _, _ = net(tx_te[sl], tcal_te[sl], tids_te[sl], th_te[sl])
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds, dim=0).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)

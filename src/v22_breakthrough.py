"""Sprint v22 Truly Orthogonal Breakthrough Architectures (ZERO overlap with _SuperPanelHistoryV19!):

Three genuinely new model families targeting a real leap into `0.365x` Kaggle Public LB:
  1. `Neural_V22_TiDE_MultiRes` (Google Research TiDE + DLinear Skip + Exact 56-day Raw Trajectory
     + Exact 16-day Future-Aligned 1Y/2Y YoY Trajectory + Exact 16-day Future Promo Lead/Lag Window
     + Granular City/State/National Holidays + OOF tx + Hurdle + EMA):
     - Pure batched dense residual blocks (ZERO slow RNNs -> ~85s/seed on 2 threads!).
     - Directly sees pre-promo cannibalization, post-promo hangover, exact weekly harmonics, and 16-day YoY shapes!
  2. `Neural_V22_FamDecomp_CrossStore` (Exact Mathematical Dual/Transpose of #1 StoreDecomp!):
     - StoreDecomp learns `y(s,f,t) = StoreMacro(s,t) + FamDev(s,f,t)` across 33 families.
     - FamDecomp_CrossStore learns `y(s,f,t) = NationalFamilyMacro(f,t) + StateFamilyMacro(state(s),f,t) + StoreDev(s,f,t)`
       using 2-Layer Cross-Store Multi-Head Self-Attention across ALL 54 STORES simultaneously on each `(date, family)`!
     - Uses RAM-lean `float16` panel caching (~350 MB/worker) so 4-6 workers run safely at 100% CPU!
  3. `DirectPanelV22_RawLagHoliday_LGBM` & `DirectPanelV22_RawLagHoliday_CatBoost`:
     - Brand-new 4-Year Direct Multi-Horizon Tabular Feature Engine (ZERO `_SuperPanelHistoryV19`!):
       * Exact granular `holidays_events.csv` (city-matched Local, state-matched Regional, National Holiday/Transfer/Bridge/Additional/WorkDay/Event + exact days-to/since next/prev national & local holidays!)
       * Exact raw multi-day lags (`t-1..t-3`, `o-7,14,21,28`), exact same-DOW target lags, exact 1Y/2Y/3Y (`364, 728, 1092d`) future-aligned lags!
       * Exact future promo lead/lag window (`p_{t-2}, p_{t-1}, p_t, p_{t+1}, p_{t+2}, p_{t-7}, p_{t+7}`) + Last-Wednesday mega-promo saturation ratio!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from torch import nn
from torch.nn import functional as F

from src.cpu_runtime import pin_worker_threads, recommend_cpu_plan
from src.neural_models import NeuralPanelData, _cumulative, _known_calendar
from src.v19_core import SIERRA_AMAZONIA_STATES
from train_v14_seq_txoil import _load_oil_series
from train_v15_fast_breakthrough import _earthquake_mask


# =============================================================================
# 0. Exact Granular Holiday Feature Builder (City / State / National / Transfer / Bridge / Dist!)
# =============================================================================


def build_granular_holidays_v22(panel: NeuralPanelData, data_dir: Path) -> np.ndarray:
    """Return `(T_all, S, 12)` exact granular holiday features matching city, state, & national Ecuador calendar."""
    T_all = panel.cutoff + panel.horizon
    S = panel.n_stores
    dates = pd.DatetimeIndex(panel.dates[:T_all])
    d_to_i = {d: i for i, d in enumerate(dates)}

    meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
    cities = meta["city"].astype(str).to_numpy()
    states = meta["state"].astype(str).to_numpy()

    hol = pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"])
    # 12 channels per (day, store):
    # 0: nat_actual_hol (Holiday not transferred, or Transfer)
    # 1: nat_transferred_orig (transferred==True — people actually WORK on this day!)
    # 2: nat_bridge
    # 3: nat_additional
    # 4: nat_workday
    # 5: nat_event
    # 6: reg_hol_match (Regional matching store's exact state)
    # 7: loc_hol_match (Local matching store's exact city — e.g. Ambato Aug 24, Riobamba Aug 15, Guayaquil Jul 24/25!)
    # 8: any_eff_hol_lead1 (tomorrow is effective holiday for this store)
    # 9: any_eff_hol_lag1  (yesterday was effective holiday for this store)
    # 10: nat_hol_lag2
    # 11: days_to_next_nat_hol (exp(-dist/3.0) proximity bell!)
    H_mat = np.zeros((T_all, S, 12), dtype=np.float32)

    for row in hol.itertuples(index=False):
        di = d_to_i.get(row.date)
        if di is None:
            continue
        loc = str(row.locale)
        lname = str(row.locale_name)
        htype = str(row.type)
        trans = bool(row.transferred)

        if loc == "National":
            if htype == "Holiday" and trans:
                H_mat[di, :, 1] = 1.0
            elif (htype == "Holiday" and not trans) or htype == "Transfer":
                H_mat[di, :, 0] = 1.0
            elif htype == "Bridge":
                H_mat[di, :, 2] = 1.0
            elif htype == "Additional":
                H_mat[di, :, 3] = 1.0
            elif htype == "Work Day":
                H_mat[di, :, 4] = 1.0
            elif htype == "Event":
                H_mat[di, :, 5] = 1.0
        elif loc == "Regional" and not trans:
            mask = states == lname
            if mask.any():
                H_mat[di, mask, 6] = 1.0
        elif loc == "Local" and not trans:
            mask = cities == lname
            if mask.any():
                H_mat[di, mask, 7] = 1.0

    eff = np.clip(H_mat[:, :, 0] + H_mat[:, :, 2] + H_mat[:, :, 3] + H_mat[:, :, 6] + H_mat[:, :, 7], 0.0, 1.0)
    H_mat[:-1, :, 8] = eff[1:]
    H_mat[1:, :, 9] = eff[:-1]
    H_mat[2:, :, 10] = H_mat[:-2, :, 0]

    # Exact forward proximity to next national holiday (days 0..10)
    nat_days = np.where(H_mat[:, 0, 0] > 0.5)[0]
    if len(nat_days) > 0:
        idx_all = np.arange(T_all)
        pos = np.searchsorted(nat_days, idx_all)
        pos_c = np.minimum(pos, len(nat_days) - 1)
        dist = np.where(pos < len(nat_days), nat_days[pos_c] - idx_all, 30)
        H_mat[:, :, 11] = np.exp(-np.clip(dist, 0, 30) / 3.0)[:, None]
    return H_mat


# =============================================================================
# 1. Neural_V22_TiDE_MultiRes (56d Raw Seq + 16d Exact 1Y/2Y YoY + 16d Future Lead/Lag Covariates!)
# =============================================================================


class _TiDEDataV22:
    """Fast vectorized tensor builder for TiDE Multi-Resolution 16-day Joint Sequence Forecasting."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray, lookback: int = 56):
        self.cutoff = panel.cutoff
        self.h = panel.horizon
        self.L = lookback
        self.nstore, self.nfam = panel.n_stores, panel.n_families
        self.nseries = self.nstore * self.nfam
        T_all = self.cutoff + self.h

        sales_3d = panel.sales[: self.cutoff].reshape(self.cutoff, self.nstore, self.nfam)
        opened = np.nansum(sales_3d, axis=-1) > 0
        eq = _earthquake_mask(panel.dates[: self.cutoff])
        valid_3d = np.isfinite(sales_3d) & opened[:, :, None] & (~eq[:, None, None])
        log_3d = np.where(valid_3d, np.log1p(np.clip(sales_3d, 0.0, None)), 0.0).astype(np.float32)

        promo_raw = np.clip(panel.promos[:T_all].reshape(T_all, self.nstore, self.nfam), 0.0, None).astype(np.float32)
        promo_3d = np.log1p(promo_raw).astype(np.float32)
        fam_promo = promo_3d.mean(axis=1, keepdims=True)
        store_promo = promo_3d.mean(axis=2, keepdims=True)

        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.store_state = pd.Categorical(meta["state"]).codes.copy().astype(np.int64)
        self.store_kind = pd.Categorical(meta["type"]).codes.copy().astype(np.int64)
        self.store_cluster = pd.Categorical(meta["cluster"]).codes.copy().astype(np.int64)
        self.store_city = pd.Categorical(meta["city"]).codes.copy().astype(np.int64)
        self.is_sierra = meta["state"].isin(SIERRA_AMAZONIA_STATES).to_numpy(dtype=np.float32)

        peer_promo = np.empty_like(promo_3d)
        for k in np.unique(self.store_kind):
            sub = self.store_kind == k
            peer_promo[:, sub] = promo_3d[:, sub].mean(axis=1, keepdims=True)

        fam_mean = (log_3d.sum(axis=1) / np.maximum(1.0, valid_3d.sum(axis=1))).astype(np.float32)
        state_peer = np.zeros_like(log_3d)
        for st in np.unique(self.store_state):
            sub = self.store_state == st
            state_peer[:, sub] = log_3d[:, sub].sum(axis=1, keepdims=True) / np.maximum(1.0, valid_3d[:, sub].sum(axis=1, keepdims=True))

        self.tx_norm = (full_tx[:T_all] / 8.0).astype(np.float32)
        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)
        self.hol = build_granular_holidays_v22(panel, data_dir)  # (T_all, S, 12)

        dates = pd.DatetimeIndex(panel.dates[:T_all])
        self.doy = dates.dayofyear.to_numpy(dtype=np.float32)
        self.dow_oh = np.eye(7, dtype=np.float32)[dates.dayofweek.to_numpy()]
        dom = dates.day.to_numpy(dtype=np.float32)
        dim = dates.days_in_month.to_numpy(dtype=np.float32)
        semi = np.where(dom < 16, (dom - 1.0) / 15.0, (dom - 16.0) / np.maximum(dim - 15.0, 1.0))
        theta = 2.0 * np.pi * self.doy / 365.25
        # Compact rich calendar (14 dims): dow_oh(7) + sin/cos(doy, 2*doy) + sin/cos(semi) + payday_flag + last_wed_flag + oil_shock
        is_pay = ((dom == 1) | (dom == 15) | (dom == 16) | (dom >= dim - 1)).astype(np.float32)
        is_last_wed = ((dates.dayofweek == 2) & ((dim - dom) < 7)).astype(np.float32)
        self.cal_rich = np.column_stack(
            [
                self.dow_oh,
                np.sin(theta), np.cos(theta), np.sin(2.0 * theta), np.cos(2.0 * theta),
                np.sin(2.0 * np.pi * semi), np.cos(2.0 * np.pi * semi),
                is_pay, is_last_wed, self.oil_shock[:T_all],
            ]
        ).astype(np.float32)  # (T_all, 16)

        # Reshape series-indexed arrays to (T, nseries) for O(1) vectorized batch indexing
        self.log_2d = log_3d.reshape(self.cutoff, self.nseries)
        self.valid_2d = valid_3d.reshape(self.cutoff, self.nseries)
        self.promo_2d = promo_3d.reshape(T_all, self.nseries)
        self.fam_promo_2d = np.broadcast_to(fam_promo, promo_3d.shape).reshape(T_all, self.nseries)
        self.peer_promo_2d = peer_promo.reshape(T_all, self.nseries)
        self.store_promo_2d = np.broadcast_to(store_promo, promo_3d.shape).reshape(T_all, self.nseries)
        self.fam_mean_2d = np.broadcast_to(fam_mean[:, None, :], log_3d.shape).reshape(self.cutoff, self.nseries)
        self.state_peer_2d = state_peer.reshape(self.cutoff, self.nseries)

        # Promo lead/lag (-1, +1, -7) precomputed across T_all
        self.p_lag1 = np.vstack([self.promo_2d[:1], self.promo_2d[:-1]])
        self.p_lead1 = np.vstack([self.promo_2d[1:], self.promo_2d[-1:]])
        self.p_lag7 = np.vstack([np.repeat(self.promo_2d[:1], 7, axis=0), self.promo_2d[:-7]])

        self.ser_store = np.repeat(np.arange(self.nstore, dtype=np.int64), self.nfam)
        self.ser_fam = np.tile(np.arange(self.nfam, dtype=np.int64), self.nstore)

    def make_batch(self, origins: np.ndarray, series: np.ndarray, with_targets: bool = True):
        B = len(origins)
        L, H = self.L, self.h
        s_idx = self.ser_store[series]
        f_idx = self.ser_fam[series]

        # Past L=56 days: (B, L)
        t_past = origins[:, None] - L + np.arange(L)[None, :]
        ser_p = series[:, None]
        st_p = s_idx[:, None]

        y_p = self.log_2d[t_past, ser_p]
        v_p = self.valid_2d[t_past, ser_p].astype(np.float32)
        n28 = np.maximum(1.0, v_p[:, -28:].sum(axis=1, keepdims=True))
        mu28 = (y_p[:, -28:] * v_p[:, -28:]).sum(axis=1, keepdims=True) / n28
        var28 = np.maximum(0.0, ((y_p[:, -28:] - mu28) ** 2 * v_p[:, -28:]).sum(axis=1, keepdims=True) / n28)
        std28 = np.sqrt(var28)
        occ28 = ((y_p[:, -28:] > 0) * v_p[:, -28:]).sum(axis=1, keepdims=True) / n28

        # Same-DOW 4-week baseline per future horizon h (exact weekly anchor!)
        # Note: t_past[:, -28:] has indices origin-28 .. origin-1; h=0..15 aligns with (-28 + h%7), (-21 + h%7), (-14 + h%7), (-7 + h%7)!
        h_mod7 = np.arange(H) % 7
        dow_idx = np.stack([L - 28 + h_mod7, L - 21 + h_mod7, L - 14 + h_mod7, L - 7 + h_mod7], axis=0)  # (4, H)
        y_dow4 = y_p[:, dow_idx]  # (B, 4, H)
        v_dow4 = v_p[:, dow_idx]
        mu_dow = (y_dow4 * v_dow4).sum(axis=1) / np.maximum(1.0, v_dow4.sum(axis=1))  # (B, H)
        has_dow = (v_dow4.sum(axis=1) > 0).astype(np.float32)
        mu_dow = has_dow * mu_dow + (1.0 - has_dow) * mu28

        # Past centered sales + promo + chain-diff: (B, L, 4)
        p_p = self.promo_2d[t_past, ser_p]
        p28_mean = p_p[:, -28:].mean(axis=1, keepdims=True)
        fm_p = self.fam_mean_2d[t_past, ser_p]
        x_past = np.stack([y_p - mu28, v_p, p_p - p28_mean, (y_p - fm_p) * v_p], axis=-1).astype(np.float32)

        # Future H=16 days: (B, H)
        t_fut = origins[:, None] + np.arange(H)[None, :]

        # Exact 1Y (364d) & 2Y (728d) future-aligned trajectories!
        t_ly1 = np.maximum(0, t_fut - 364)
        ok_ly1 = (t_fut >= 364) & self.valid_2d[t_ly1, ser_p]
        y_ly1 = np.where(ok_ly1, self.log_2d[t_ly1, ser_p], mu28)
        # Last-year origin 14d baseline to get scale-invariant seasonal delta!
        t_lyo = np.maximum(0, origins[:, None] - 364 - 14 + np.arange(14)[None, :])
        ok_lyo = (origins[:, None] >= 378) & self.valid_2d[t_lyo, ser_p]
        mu_lyo = (self.log_2d[t_lyo, ser_p] * ok_lyo).sum(axis=1, keepdims=True) / np.maximum(1.0, ok_lyo.sum(axis=1, keepdims=True))
        has_lyo = (ok_lyo.sum(axis=1, keepdims=True) >= 3).astype(np.float32)
        yoy_delta = np.where(ok_ly1 & (has_lyo > 0.5), np.clip(y_ly1 - mu_lyo, -3.5, 3.5), 0.0)

        t_ly2 = np.maximum(0, t_fut - 728)
        ok_ly2 = (t_fut >= 728) & self.valid_2d[t_ly2, ser_p]
        y_ly2 = np.where(ok_ly2, self.log_2d[t_ly2, ser_p], mu28)

        # State peer seasonal delta (captures regional holidays & Sierra Back-to-School cleanly!)
        sp_ly1 = self.state_peer_2d[t_ly1, ser_p]
        sp_lyo = self.state_peer_2d[t_lyo, ser_p].mean(axis=1, keepdims=True)
        sp_delta = np.where((t_fut >= 378), np.clip(sp_ly1 - sp_lyo, -2.5, 2.5), 0.0)

        # Future known covariates: promo + lead/lag + peer + cal_rich(16) + hol(12) + OOF tx + YoY(5)
        p_f = self.promo_2d[t_fut, ser_p]
        pl1_f = self.p_lag1[t_fut, ser_p]
        pn1_f = self.p_lead1[t_fut, ser_p]
        pl7_f = self.p_lag7[t_fut, ser_p]
        fp_f = self.fam_promo_2d[t_fut, ser_p]
        pp_f = self.peer_promo_2d[t_fut, ser_p]
        sp_f = self.store_promo_2d[t_fut, ser_p]
        tx_f = self.tx_norm[t_fut, st_p]
        tx_o28 = self.tx_norm[t_past[:, -28:], st_p].mean(axis=1, keepdims=True)
        cal_f = self.cal_rich[t_fut]  # (B, H, 16)
        hol_f = self.hol[t_fut, st_p]  # (B, H, 12)
        h_pos = (np.arange(H, dtype=np.float32)[None, :] / 15.0).repeat(B, axis=0)
        sier_f = np.broadcast_to(self.is_sierra[s_idx][:, None], (B, H))

        x_fut = np.concatenate(
            [
                np.stack(
                    [
                        mu_dow - mu28,
                        p_f,
                        p_f - p28_mean,
                        (p_f > 0).astype(np.float32),
                        pl1_f - p_f,
                        pn1_f - p_f,
                        pl7_f - p_f,
                        fp_f,
                        pp_f,
                        sp_f,
                        tx_f,
                        tx_f - tx_o28,
                        y_ly1 - mu28,
                        ok_ly1.astype(np.float32),
                        yoy_delta,
                        y_ly2 - mu28,
                        sp_delta,
                        h_pos,
                        sier_f,
                    ],
                    axis=-1,
                ),
                cal_f,
                hol_f,
            ],
            axis=-1,
        ).astype(np.float32)  # (B, H, 19+16+12 = 47)

        static_num = np.concatenate([mu28, std28, occ28, p28_mean, self.is_sierra[s_idx][:, None]], axis=-1).astype(np.float32)
        ids = np.stack([s_idx, f_idx, self.store_kind[s_idx], self.store_state[s_idx], self.store_cluster[s_idx], self.store_city[s_idx]], axis=-1)

        out = (
            torch.from_numpy(x_past),
            torch.from_numpy(x_fut),
            torch.from_numpy(static_num),
            torch.from_numpy(ids),
            torch.from_numpy(mu_dow.astype(np.float32)),
        )
        if not with_targets:
            return out
        y_f = self.log_2d[t_fut, ser_p]
        v_f = self.valid_2d[t_fut, ser_p].astype(np.float32)
        return (*out, torch.from_numpy(y_f), torch.from_numpy(v_f))


class _ResDenseBlock(nn.Module):
    """TiDE Residual Dense Block (Linear -> SiLU -> Dropout -> Linear + Skip -> LayerNorm)."""

    def __init__(self, d_in: int, d_hid: int, d_out: int, dropout: float = 0.08):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.fc2(F.silu(self.fc1(x))))
        return self.norm(h + self.skip(x))


class _TiDEMultiResNetV22(nn.Module):
    """Google Research TiDE + DLinear Direct Skip + Hurdle Head for 16-Day Joint Retail Forecasting."""

    def __init__(self, L: int, H: int, d_past: int, d_fut: int, d_stat: int, nstore: int, nfam: int, nkind: int, nstate: int, nclust: int, ncity: int):
        super().__init__()
        self.H = H
        self.nfam = nfam
        self.store_emb = nn.Embedding(nstore, 10)
        self.fam_emb = nn.Embedding(nfam, 14)
        self.ser_emb = nn.Embedding(nstore * nfam, 8)
        self.kind_emb = nn.Embedding(nkind, 4)
        self.state_emb = nn.Embedding(nstate, 6)
        self.clust_emb = nn.Embedding(nclust, 6)
        self.city_emb = nn.Embedding(ncity, 6)

        # Feature Projection compresses per-horizon future covariates (B, H, d_fut) -> (B, H, 12)
        self.fut_proj = _ResDenseBlock(d_fut, 48, 12, dropout=0.06)

        # Dense Encoder fuses flattened 56d past + flattened 16d projected future + static metadata
        enc_in = L * d_past + H * 12 + d_stat + (10 + 14 + 8 + 4 + 6 + 6 + 6)
        self.enc1 = _ResDenseBlock(enc_in, 256, 192, dropout=0.10)
        self.enc2 = _ResDenseBlock(192, 192, 160, dropout=0.08)

        # Dense Decoder -> (B, H, 28)
        self.dec = _ResDenseBlock(160, 224, H * 28, dropout=0.08)

        # Temporal Decoder fuses per-horizon decoded state (28) + full future covariates (d_fut) + fam_emb(14)
        self.temp_dec = _ResDenseBlock(28 + d_fut + 14, 96, 64, dropout=0.06)
        self.out_head = nn.Linear(64, 2)  # [occ_logit, pos_delta]

        # Direct DLinear-style skip from past 56d sales + per-horizon future covariates directly to (B, H)
        self.dlinear_past = nn.Linear(L, H)
        nn.init.zeros_(self.dlinear_past.weight)
        nn.init.zeros_(self.dlinear_past.bias)
        self.fut_skip = nn.Linear(d_fut, 2)
        nn.init.zeros_(self.fut_skip.weight)
        nn.init.zeros_(self.fut_skip.bias)

    def forward(self, x_past, x_fut, stat, ids, mu_dow):
        B = x_past.shape[0]
        se = self.store_emb(ids[:, 0])
        fe = self.fam_emb(ids[:, 1])
        sere = self.ser_emb(ids[:, 0] * self.nfam + ids[:, 1])
        emb = torch.cat(
            [se, fe, sere, self.kind_emb(ids[:, 2]), self.state_emb(ids[:, 3]), self.clust_emb(ids[:, 4]), self.city_emb(ids[:, 5]), stat],
            dim=-1,
        )

        fp = self.fut_proj(x_fut)  # (B, H, 12)
        enc_in = torch.cat([x_past.flatten(1), fp.flatten(1), emb], dim=-1)
        h = self.enc2(self.enc1(enc_in))
        dec_h = self.dec(h).reshape(B, self.H, 28)

        fe_h = fe[:, None, :].expand(-1, self.H, -1)
        td = self.temp_dec(torch.cat([dec_h, x_fut, fe_h], dim=-1))
        out = self.out_head(td) + self.fut_skip(x_fut)  # (B, H, 2)

        dlin = self.dlinear_past(x_past[:, :, 0])  # (B, H)
        occ_logit = out[:, :, 0]
        pos_val = F.softplus(mu_dow + dlin + out[:, :, 1])
        return occ_logit, pos_val


def predict_v22_tide_multires(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 2211,
    steps: int = 4400,
    batch_size: int = 128,
    threads: int = 2,
) -> np.ndarray:
    """Train TiDE Multi-Resolution 16-day Joint Sequence Network (pure batched dense -> blazing fast on CPU!)."""
    torch.manual_seed(seed)
    pin_worker_threads(threads)
    rng = np.random.default_rng(seed)
    data = _TiDEDataV22(panel, data_dir, full_tx=full_tx, lookback=56)

    lo_all = max(data.L + 10, data.cutoff - 1250)
    hi_all = data.cutoff - data.h
    all_orig = np.arange(lo_all, hi_all + 1)
    target_doy = float(data.doy[min(data.cutoff + 7, len(data.doy) - 1)])
    doy_diff = np.minimum(np.abs(data.doy[all_orig + 7] - target_doy), 365.25 - np.abs(data.doy[all_orig + 7] - target_doy))
    rec_orig = all_orig[all_orig >= max(lo_all, data.cutoff - 260)]
    sea_orig = all_orig[(doy_diff <= 45.0) & (all_orig < data.cutoff - 120)]

    n_pool = 160000
    n_rec = int(n_pool * 0.45)
    n_sea = int(n_pool * 0.25) if len(sea_orig) > 10 else 0
    n_uni = n_pool - n_rec - n_sea
    orig_pool = np.concatenate(
        [
            rng.choice(rec_orig, size=n_rec, replace=True),
            rng.choice(sea_orig, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64),
            rng.choice(all_orig, size=n_uni, replace=True),
        ]
    )
    rng.shuffle(orig_pool)
    ser_pool = rng.integers(0, data.nseries, size=n_pool)

    xp0, xf0, st0, _, _, _, _ = data.make_batch(orig_pool[:2], ser_pool[:2], with_targets=True)
    net = _TiDEMultiResNetV22(
        data.L,
        data.h,
        xp0.shape[-1],
        xf0.shape[-1],
        st0.shape[-1],
        data.nstore,
        data.nfam,
        int(data.store_kind.max()) + 1,
        int(data.store_state.max()) + 1,
        int(data.store_cluster.max()) + 1,
        int(data.store_city.max()) + 1,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.008)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        ix = rng.integers(0, n_pool, size=batch_size)
        xp, xf, st, ids, mu_dow, yf, vf = data.make_batch(orig_pool[ix], ser_pool[ix], with_targets=True)
        occ_logit, pos_val = net(xp, xf, st, ids, mu_dow)
        pred = torch.sigmoid(occ_logit) * pos_val
        inc = (yf > 0).float()

        v_sum = vf.sum().clamp_min(1.0)
        fit_loss = ((pred - yf).square() * vf).sum() / v_sum
        occ_loss = (F.binary_cross_entropy_with_logits(occ_logit, inc, reduction="none") * vf).sum() / v_sum
        pos_m = inc * vf
        sale_loss = ((pos_val - yf).square() * pos_m).sum() / pos_m.sum().clamp_min(1.0)
        loss = fit_loss + 0.20 * occ_loss + 0.14 * sale_loss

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
    all_ser = np.arange(data.nseries, dtype=np.int64)
    all_o = np.full(data.nseries, data.cutoff, dtype=np.int64)
    preds = []
    with torch.inference_mode():
        for left in range(0, data.nseries, 256):
            sl = slice(left, left + 256)
            xp, xf, st, ids, mu_dow = data.make_batch(all_o[sl], all_ser[sl], with_targets=False)
            occ, pos = net(xp, xf, st, ids, mu_dow)
            preds.append((torch.sigmoid(occ) * pos).clamp(0.0, 18.0))
    return np.expm1(torch.cat(preds, dim=0).numpy().T)  # (H, nseries)


# =============================================================================
# 2. DirectPanelV22_RawLagHoliday (ZERO _SuperPanelHistoryV19! Raw Lags + Exact Granular Holidays!)
# =============================================================================


class _RawLagHolidayEngineV22:
    """100%-Independent 4-Year Raw-Lag & Granular-Holiday Feature Engine (ZERO _SuperPanelHistoryV19!)."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray):
        self.cutoff = panel.cutoff
        self.h = panel.horizon
        self.nstore, self.nfam = panel.n_stores, panel.n_families
        T, S, F_n = self.cutoff, self.nstore, self.nfam
        T_all = T + self.h

        raw_sales = panel.sales[:T].reshape(T, S, F_n)
        self.opened = np.nansum(raw_sales, axis=-1) > 0
        eq = _earthquake_mask(panel.dates[:T])
        self.valid = np.isfinite(raw_sales) & self.opened[:, :, None] & (~eq[:, None, None])
        self.log = np.where(self.valid, np.log1p(np.clip(raw_sales, 0.0, None)), 0.0).astype(np.float32)

        p_raw = np.clip(panel.promos[:T_all].reshape(T_all, S, F_n), 0.0, None).astype(np.float32)
        self.p_raw = p_raw
        self.p_log = np.log1p(p_raw).astype(np.float32)

        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.store_kind = pd.Categorical(meta["type"]).codes.astype(np.int32)
        self.store_state = pd.Categorical(meta["state"]).codes.astype(np.int32)
        self.store_cluster = pd.Categorical(meta["cluster"]).codes.astype(np.int32)
        self.store_city = pd.Categorical(meta["city"]).codes.astype(np.int32)
        self.is_sierra = meta["state"].isin(SIERRA_AMAZONIA_STATES).to_numpy(dtype=np.float32)

        # Causal prefix sums (daily stride=1 and weekly same-DOW stride=7)
        v_f = self.valid.astype(np.float32)
        self.cy1 = _cumulative((self.log * v_f).astype(np.float32), 1)
        self.cy2_1 = _cumulative(((self.log ** 2) * v_f).astype(np.float32), 1)
        self.cv1 = _cumulative(v_f, 1)
        self.cpos1 = _cumulative(((self.log > 0) * v_f).astype(np.float32), 1)
        self.cy7 = _cumulative((self.log * v_f).astype(np.float32), 7)
        self.cv7 = _cumulative(v_f, 7)

        # Family-level & State-level peer daily logs (for cross-store / cross-state context)
        self.fam_mean = (self.log.sum(axis=1) / np.maximum(1.0, v_f.sum(axis=1))).astype(np.float32)  # (T, F)
        self.store_mean = (self.log.sum(axis=2) / np.maximum(1.0, v_f.sum(axis=2))).astype(np.float32)  # (T, S)
        self.fam_promo = self.p_log.mean(axis=1).astype(np.float32)  # (T_all, F)
        self.store_promo = self.p_log.mean(axis=2).astype(np.float32)  # (T_all, S)
        self.peer_promo = np.empty_like(self.p_log)
        for k in np.unique(self.store_kind):
            sub = self.store_kind == k
            self.peer_promo[:, sub] = self.p_log[:, sub].mean(axis=1, keepdims=True)

        # Causal promo rolling 28d mean & max (for Last-Wednesday mega-promo saturation ratio!)
        cp1 = _cumulative(self.p_log[:T_all], 1)
        lo28 = np.maximum(0, np.arange(T_all) - 28)
        self.p_roll28 = ((cp1[np.arange(T_all)] - cp1[lo28]) / np.maximum(1.0, (np.arange(T_all) - lo28)[:, None, None])).astype(np.float32)

        # Causal run0_log
        run0 = np.empty((T + 1, S, F_n), dtype=np.float32)
        cur = np.full((S, F_n), 180.0, dtype=np.float32)
        run0[0] = cur
        for d in range(T):
            cur = np.where((self.log[d] > 0) & self.valid[d], 0.0, np.minimum(cur + 1.0, 365.0))
            run0[d + 1] = cur
        self.run0_log = np.log1p(run0)

        # Granular 12-channel Ecuador city/state/national holidays + oil + OOF tx
        self.hol = build_granular_holidays_v22(panel, data_dir)
        self.full_tx = full_tx[:T_all].astype(np.float32)
        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)

        dates = pd.DatetimeIndex(panel.dates[:T_all])
        self.doy = dates.dayofyear.to_numpy(dtype=np.float32)
        self.dow = dates.dayofweek.to_numpy(dtype=np.int32)
        self.dom = dates.day.to_numpy(dtype=np.float32)
        self.dim = dates.days_in_month.to_numpy(dtype=np.float32)
        self.month = dates.month.to_numpy(dtype=np.int32) - 1
        self.semi_phase = np.where(self.dom < 16, (self.dom - 1.0) / 15.0, (self.dom - 16.0) / np.maximum(self.dim - 15.0, 1.0)).astype(np.float32)
        self.is_payday = ((self.dom == 1) | (self.dom == 15) | (self.dom == 16) | (self.dom >= self.dim - 1)).astype(np.float32)
        self.is_last_wed = ((self.dow == 2) & ((self.dim - self.dom) < 7)).astype(np.float32)
        self.bts_sierra = np.exp(-0.5 * ((self.doy - 234.0) / 18.0) ** 2).astype(np.float32)

    def _win_mean(self, cum_a, cum_v, e_idx, s_idx, w):
        lo = np.maximum(0, e_idx - w)
        cnt = cum_v[e_idx, s_idx] - cum_v[lo, s_idx]
        return (cum_a[e_idx, s_idx] - cum_a[lo, s_idx]) / np.maximum(1.0, cnt), cnt

    def featurize_block(self, o_arr: np.ndarray, t_arr: np.ndarray, s_arr: np.ndarray):
        """Return `(B*F, nfeat)` and anchor `mu_dow` `(B*F,)` for a batch of store-days."""
        B = len(s_arr)
        F_n = self.nfam
        T_all = self.cutoff + self.h

        # Multi-scale daily means & volatility
        m7, _ = self._win_mean(self.cy1, self.cv1, o_arr, s_arr, 7)
        m14, _ = self._win_mean(self.cy1, self.cv1, o_arr, s_arr, 14)
        m28, n28 = self._win_mean(self.cy1, self.cv1, o_arr, s_arr, 28)
        m91, n91 = self._win_mean(self.cy1, self.cv1, o_arr, s_arr, 91)
        m364, _ = self._win_mean(self.cy1, self.cv1, o_arr, s_arr, 364)
        m28_sq, _ = self._win_mean(self.cy2_1, self.cv1, o_arr, s_arr, 28)
        m91_sq, _ = self._win_mean(self.cy2_1, self.cv1, o_arr, s_arr, 91)
        std28 = np.sqrt(np.maximum(0.0, m28_sq - m28 * m28))
        std91 = np.sqrt(np.maximum(0.0, m91_sq - m91 * m91))
        occ28, _ = self._win_mean(self.cpos1, self.cv1, o_arr, s_arr, 28)
        occ91, _ = self._win_mean(self.cpos1, self.cv1, o_arr, s_arr, 91)

        # Exact same-DOW anchor: most recent same-DOW before origin `o`!
        # Since target `t >= o`, exact same-DOW just before `o` is `last_dow = t - 7 * ceil((t - o + 1)/7)`
        k_back = ((t_arr - o_arr) // 7) + 1
        last_dow = np.maximum(0, t_arr - 7 * k_back)  # strictly < o_arr!
        # Same-DOW 4-week, 8-week, 16-week means via stride-7 cumulative sums (shifted +7 to include last_dow!)
        end7 = last_dow + 7
        def _dow_mean(n_wks):
            lo7 = np.maximum(0, end7 - 7 * n_wks)
            cnt = self.cv7[end7, s_arr] - self.cv7[lo7, s_arr]
            return (self.cy7[end7, s_arr] - self.cy7[lo7, s_arr]) / np.maximum(1.0, cnt), cnt

        dw4, cdw4 = _dow_mean(4)
        dw8, cdw8 = _dow_mean(8)
        dw16, cdw16 = _dow_mean(16)
        # Clean Bayesian shrunk DOW anchor (ZERO cliff!)
        mu_anchor = (dw4 * cdw4 + 2.0 * m28) / (cdw4 + 2.0)

        # Exact raw lags (yesterday o-1, o-2, o-3, o-7, last_dow, last_dow-7)
        def _lag_at(d_idx):
            d_c = np.maximum(0, d_idx)
            ok = (d_idx >= 0)[:, None] & self.valid[d_c, s_arr]
            return np.where(ok, self.log[d_c, s_arr], m28), ok.astype(np.float32)

        l1, _ = _lag_at(o_arr - 1)
        l2, _ = _lag_at(o_arr - 2)
        l3, _ = _lag_at(o_arr - 3)
        l7, _ = _lag_at(o_arr - 7)
        ldow1, _ = _lag_at(last_dow)
        ldow2, _ = _lag_at(last_dow - 7)

        # Exact 1Y (364d), 2Y (728d), 3Y (1092d) future-aligned lags + 7d smoothed YoY!
        ly1_pt, ok_ly1 = _lag_at(t_arr - 364)
        ly2_pt, _ = _lag_at(t_arr - 728)
        ly3_pt, _ = _lag_at(t_arr - 1092)
        ly1_w7, cly1 = self._win_mean(self.cy1, self.cv1, np.maximum(0, t_arr - 364 + 4), s_arr, 7)
        ly1_o28, clyo = self._win_mean(self.cy1, self.cv1, np.maximum(0, o_arr - 364), s_arr, 28)
        has_yoy = (o_arr >= 392)[:, None]
        yoy_shape = np.where(has_yoy & (cly1 >= 2) & (clyo >= 5), np.clip(ly1_w7 - ly1_o28, -3.5, 3.5), 0.0)
        yoy_growth = np.where(has_yoy & (clyo >= 5), np.clip(m28 - ly1_o28, -3.0, 3.0), 0.0)

        # Exact future promo window: p_{t-2}, p_{t-1}, p_t, p_{t+1}, p_{t+2}, p_{t-7}, p_{t+7} + saturation!
        p_t = self.p_log[t_arr, s_arr]
        p_m1 = self.p_log[np.maximum(0, t_arr - 1), s_arr]
        p_m2 = self.p_log[np.maximum(0, t_arr - 2), s_arr]
        p_p1 = self.p_log[np.minimum(T_all - 1, t_arr + 1), s_arr]
        p_p2 = self.p_log[np.minimum(T_all - 1, t_arr + 2), s_arr]
        p_m7 = self.p_log[np.maximum(0, t_arr - 7), s_arr]
        p_p7 = self.p_log[np.minimum(T_all - 1, t_arr + 7), s_arr]
        p_o28 = self.p_roll28[np.maximum(0, o_arr - 1), s_arr]
        p_raw_t = self.p_raw[t_arr, s_arr]
        p_sat_flag = (p_raw_t >= 180.0).astype(np.float32)
        fp_t = self.fam_promo[t_arr]  # (B, F)
        pp_t = self.peer_promo[t_arr, s_arr]
        sp_t = np.broadcast_to(self.store_promo[t_arr, s_arr][:, None], (B, F_n))
        run0_t = self.run0_log[o_arr, s_arr]

        # Store-family level relative to chain family mean & store mean
        o_m1 = np.maximum(0, o_arr - 1)
        fm_cur = self.fam_mean[o_m1]  # (B, F)
        sm_cur = np.broadcast_to(self.store_mean[o_m1, s_arr][:, None], (B, F_n))

        # Per-series stacked tensor: (B, F, 47) — well-conditioned for BOTH GBDT & Neural!
        p_raw_scaled = np.clip(p_raw_t / 150.0, 0.0, 8.0)
        is_open_hist = (n28 > 0).astype(np.float32)
        ser_feats = np.stack(
            [
                mu_anchor, m7 - mu_anchor, m14 - mu_anchor, m28 - mu_anchor, m91 - mu_anchor, m364 - mu_anchor,
                dw4 - mu_anchor, dw8 - mu_anchor, dw16 - mu_anchor,
                l1 - mu_anchor, l2 - mu_anchor, l3 - mu_anchor, l7 - mu_anchor, ldow1 - mu_anchor, ldow2 - mu_anchor,
                m7 - m28, m14 - m91, m28 - m364,
                std28, std91, occ28, occ91, run0_t,
                ly1_pt - mu_anchor, ok_ly1, ly2_pt - mu_anchor, ly3_pt - mu_anchor, ly1_w7 - mu_anchor, yoy_shape, yoy_growth,
                p_t, p_t - p_o28, (p_t > 0).astype(np.float32), p_raw_scaled, p_sat_flag,
                p_m1 - p_t, p_m2 - p_t, p_p1 - p_t, p_p2 - p_t, p_m7 - p_t, p_p7 - p_t,
                fp_t, pp_t, sp_t, fm_cur, sm_cur, is_open_hist,
            ],
            axis=-1,
        ).astype(np.float32)  # 47 features

        # Day-store context (shared across F): hol(12) + calendar(11) + tx(2) + oil(2) + cat_ids(7) = 34
        tx_t = self.full_tx[t_arr, s_arr] / 8.0
        tx_o = self.full_tx[o_m1, s_arr] / 8.0
        h_val = (t_arr - o_arr + 1).astype(np.float32) / 16.0
        doy_rad = 2.0 * np.pi * self.doy[t_arr] / 365.25
        sier = self.is_sierra[s_arr]
        day_ctx = np.column_stack(
            [
                self.hol[t_arr, s_arr],  # 12
                h_val, self.doy[t_arr] / 366.0, np.sin(doy_rad), np.cos(doy_rad), self.dom[t_arr] / 31.0,
                self.semi_phase[t_arr], self.is_payday[t_arr], self.is_last_wed[t_arr],
                self.bts_sierra[t_arr], self.bts_sierra[t_arr] * sier, sier,
                tx_t, tx_t - tx_o, self.oil_norm[t_arr], self.oil_shock[t_arr],
                # Categorical columns (7 + family_id = 8)
                s_arr.astype(np.float32), self.dow[t_arr].astype(np.float32), self.month[t_arr].astype(np.float32),
                self.store_kind[s_arr].astype(np.float32), self.store_state[s_arr].astype(np.float32),
                self.store_cluster[s_arr].astype(np.float32), self.store_city[s_arr].astype(np.float32),
            ]
        ).astype(np.float32)  # 12 + 11 + 4 + 7 = 34

        day_rep = np.broadcast_to(day_ctx[:, None, :], (B, F_n, day_ctx.shape[-1]))
        fam_rep = np.broadcast_to(np.arange(F_n, dtype=np.float32)[None, :, None], (B, F_n, 1))
        X_blk = np.concatenate([ser_feats, day_rep, fam_rep], axis=-1).reshape(B * F_n, -1)
        return X_blk, mu_anchor.reshape(B * F_n)


def build_flat_rawlag_v22(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    n_store_days: int = 26000,
    seed: int = 2201,
):
    """Build 100%-independent 4-year Raw-Lag + Granular-Holiday flat matrix for LGBM & CatBoost."""
    eng = _RawLagHolidayEngineV22(panel, data_dir, full_tx)
    rng = np.random.default_rng(seed)

    lo_all = max(200, eng.cutoff - 1350)
    hi_all = eng.cutoff
    all_days = np.arange(lo_all, hi_all)
    target_doy = float(eng.doy[min(eng.cutoff + 7, len(eng.doy) - 1)])
    doy_diff = np.minimum(np.abs(eng.doy[all_days] - target_doy), 365.25 - np.abs(eng.doy[all_days] - target_doy))
    season_days = all_days[(doy_diff <= 45.0) & (all_days < eng.cutoff - 120)]

    n_rec = int(n_store_days * 0.45)
    n_sea = int(n_store_days * 0.25) if len(season_days) > 10 else 0
    n_uni = n_store_days - n_rec - n_sea
    t_tr = np.concatenate(
        [
            rng.integers(max(200, eng.cutoff - 260), hi_all, size=n_rec),
            rng.choice(season_days, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64),
            rng.integers(lo_all, hi_all, size=n_uni),
        ]
    )
    rng.shuffle(t_tr)
    o_tr = t_tr - rng.integers(eng.h, size=len(t_tr))
    s_tr = rng.integers(eng.nstore, size=len(t_tr))
    keep = eng.opened[t_tr, s_tr]
    t_tr, o_tr, s_tr = t_tr[keep], o_tr[keep], s_tr[keep]

    F_n = eng.nfam
    x0, _ = eng.featurize_block(o_tr[:1], t_tr[:1], s_tr[:1])
    nf = x0.shape[-1]

    def _pack(o_a, t_a, s_a, with_y: bool):
        N_sd = len(s_a)
        X_out = np.empty((N_sd * F_n, nf), dtype=np.float32)
        mu_out = np.empty(N_sd * F_n, dtype=np.float32)
        h_out = np.empty(N_sd * F_n, dtype=np.int32)
        y_out = np.empty(N_sd * F_n, dtype=np.float32) if with_y else None
        v_out = np.empty(N_sd * F_n, dtype=bool) if with_y else None
        age_out = np.empty(N_sd * F_n, dtype=np.float32) if with_y else None
        for left in range(0, N_sd, 512):
            right = min(N_sd, left + 512)
            sl = slice(left, right)
            xb, mub = eng.featurize_block(o_a[sl], t_a[sl], s_a[sl])
            r0, r1 = left * F_n, right * F_n
            X_out[r0:r1] = xb
            mu_out[r0:r1] = mub
            h_out[r0:r1] = np.repeat((t_a[sl] - o_a[sl] + 1).astype(np.int32), F_n)
            if with_y:
                y_out[r0:r1] = eng.log[t_a[sl], s_a[sl]].reshape(-1)
                v_out[r0:r1] = eng.valid[t_a[sl], s_a[sl]].reshape(-1)
                age_out[r0:r1] = np.repeat((eng.cutoff - t_a[sl]).astype(np.float32), F_n)
        return X_out, mu_out, h_out, y_out, v_out, age_out

    X_tr, mu_tr, h_tr, y_tr, v_tr, age_tr = _pack(o_tr, t_tr, s_tr, with_y=True)
    X_tr, mu_tr, h_tr, y_tr, age_tr = X_tr[v_tr], mu_tr[v_tr], h_tr[v_tr], y_tr[v_tr], age_tr[v_tr]
    sw_tr = np.where(age_tr <= 180, 1.35, np.where(age_tr <= 365, 1.05, 0.80)).astype(np.float32)

    H, S = panel.horizon, eng.nstore
    t_te = np.repeat(np.arange(eng.cutoff, eng.cutoff + H), S)
    o_te = np.full_like(t_te, eng.cutoff)
    s_te = np.tile(np.arange(S), H)
    X_te, mu_te, h_te, _, _, _ = _pack(o_te, t_te, s_te, with_y=False)

    # Last 8 columns are categorical: store, dow, month, kind, state, cluster, city, family
    cat_cols = list(range(nf - 8, nf))
    return X_tr, y_tr, mu_tr, sw_tr, h_tr, X_te, mu_te, h_te, cat_cols


def predict_rawlag_v22_lgbm(X_tr, y_tr, mu_tr, sw_tr, h_tr, X_te, mu_te, h_te, cat_cols, seed: int = 2231) -> np.ndarray:
    """100%-CPU Horizon-Split Raw-Lag+Granular-Holiday LightGBM (4w x 4t ThreadPool, zero RAM copy)."""
    plan = recommend_cpu_plan()
    pool_w, t_per_w = plan.lgbm_pool

    regimes = []
    for lo_h, hi_h, lr_d, leaves in [(5, 16, 0.032, 127), (1, 4, 0.034, 111)]:
        m_te = (h_te >= lo_h) & (h_te <= hi_h)
        m_tr_soft = (h_tr >= max(1, lo_h - 2)) & (h_tr <= min(16, hi_h + 2))
        sw_sub = sw_tr[m_tr_soft] * np.where((h_tr[m_tr_soft] >= lo_h) & (h_tr[m_tr_soft] <= hi_h), 1.0, 0.35)
        Xs, ys, mus = X_tr[m_tr_soft], y_tr[m_tr_soft], mu_tr[m_tr_soft]
        pos_s = ys > 0
        regimes.append(
            dict(
                lo_h=lo_h, lr_d=lr_d, leaves=leaves, m_te=m_te, Xs=Xs, res=ys - mus, sw=sw_sub,
                Xte_s=X_te[m_te], mute_s=mu_te[m_te],
                Xs_pos=Xs[pos_s], res_pos=ys[pos_s] - mus[pos_s], sw_pos=sw_sub[pos_s], y_bin=pos_s.astype(np.int32),
            )
        )

    def _fit(r_idx: int, kind: str) -> tuple[int, str, np.ndarray]:
        r = regimes[r_idx]
        if kind == "l2":
            m = LGBMRegressor(
                n_estimators=900, learning_rate=r["lr_d"], num_leaves=r["leaves"], min_child_samples=55,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.62, reg_alpha=1.5, reg_lambda=10.0,
                max_bin=255, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=seed + r["lo_h"],
            )
            m.fit(r["Xs"], r["res"], sample_weight=r["sw"], categorical_feature=cat_cols)
            return r_idx, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)
        if kind == "hub":
            m = LGBMRegressor(
                objective="huber", alpha=0.85,
                n_estimators=800, learning_rate=r["lr_d"], num_leaves=min(r["leaves"], 111), min_child_samples=60,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.62, reg_alpha=1.5, reg_lambda=10.0,
                max_bin=255, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=seed + r["lo_h"] + 100,
            )
            m.fit(r["Xs"], r["res"], sample_weight=r["sw"], categorical_feature=cat_cols)
            return r_idx, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)
        if kind == "clf":
            m = LGBMClassifier(
                n_estimators=550, learning_rate=0.042, num_leaves=85, min_child_samples=50,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.62, reg_alpha=1.0, reg_lambda=8.0,
                max_bin=255, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=seed + r["lo_h"] + 200,
            )
            m.fit(r["Xs"], r["y_bin"], sample_weight=r["sw"], categorical_feature=cat_cols)
            return r_idx, kind, m.predict_proba(r["Xte_s"])[:, 1]
        m = LGBMRegressor(
            n_estimators=850, learning_rate=r["lr_d"], num_leaves=r["leaves"], min_child_samples=50,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.62, reg_alpha=1.5, reg_lambda=10.0,
            max_bin=255, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=seed + r["lo_h"] + 300,
        )
        m.fit(r["Xs_pos"], r["res_pos"], sample_weight=r["sw_pos"], categorical_feature=cat_cols)
        return r_idx, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)

    tasks = [(r_idx, kind) for r_idx in range(len(regimes)) for kind in ("l2", "pos", "hub", "clf")]
    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        res = {(r_i, k): arr for r_i, k, arr in ex.map(lambda a: _fit(*a), tasks)}

    pred_out = np.zeros(len(X_te), dtype=np.float64)
    for r_idx, r in enumerate(regimes):
        pred_out[r["m_te"]] = 0.45 * res[(r_idx, "l2")] + 0.15 * res[(r_idx, "hub")] + 0.40 * (res[(r_idx, "clf")] * res[(r_idx, "pos")])
    return pred_out


def predict_rawlag_v22_catboost(X_tr, y_tr, mu_tr, sw_tr, h_tr, X_te, mu_te, h_te, seed: int = 2241) -> np.ndarray:
    """100%-CPU Horizon-Split Raw-Lag+Granular-Holiday CatBoost (2w x 8t ThreadPool, Windows crash-safe)."""
    plan = recommend_cpu_plan()
    pool_w, cb_t = plan.catboost_pool

    regimes = []
    for lo_h, hi_h, iters in [(5, 16, 1300), (1, 4, 1150)]:
        m_te = (h_te >= lo_h) & (h_te <= hi_h)
        m_tr_soft = (h_tr >= max(1, lo_h - 2)) & (h_tr <= min(16, hi_h + 2))
        sw_sub = sw_tr[m_tr_soft] * np.where((h_tr[m_tr_soft] >= lo_h) & (h_tr[m_tr_soft] <= hi_h), 1.0, 0.35)
        Xs = np.ascontiguousarray(X_tr[m_tr_soft], dtype=np.float32)
        ys, mus = y_tr[m_tr_soft], mu_tr[m_tr_soft]
        pos_s = ys > 0
        regimes.append(
            dict(
                lo_h=lo_h, iters=iters, m_te=m_te, Xs=Xs, res=ys - mus, sw=sw_sub,
                Xte_s=np.ascontiguousarray(X_te[m_te], dtype=np.float32), mute_s=mu_te[m_te],
                Xs_pos=np.ascontiguousarray(Xs[pos_s], dtype=np.float32), res_pos=ys[pos_s] - mus[pos_s],
                sw_pos=sw_sub[pos_s], y_bin=pos_s.astype(np.int32),
            )
        )

    def _fit(r_idx: int, kind: str) -> tuple[int, str, np.ndarray]:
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
        res = {(r_i, k): arr for r_i, k, arr in ex.map(lambda a: _fit(*a), tasks)}

    pred_out = np.zeros(len(X_te), dtype=np.float64)
    for r_idx, r in enumerate(regimes):
        pred_out[r["m_te"]] = 0.55 * res[(r_idx, "dir")] + 0.45 * (res[(r_idx, "clf")] * res[(r_idx, "pos")])
    return pred_out


# =============================================================================
# 3. Neural_V22_FamDecomp_CrossStore (Exact Mathematical Dual of #1 StoreDecomp!)
# =============================================================================


class _FamDecompCrossStoreNetV22(nn.Module):
    """Exact Transpose Dual of #1 StoreDecomp:
    y(s, f, t) = NationalFamilyMacro(f, t) + StateFamilyMacro(state(s), f, t) + Zero-Centered StoreDev(s, f, t)
    with 2-Layer Cross-Store Multi-Head Self-Attention across ALL 54 STORES on each (date, family)!
    """

    def __init__(self, eng: _RawLagHolidayEngineV22, n_ser: int, n_ctx: int, d_model: int = 64):
        super().__init__()
        S, F_n = eng.nstore, eng.nfam
        self.S, self.F_n = S, F_n
        self.n_states = int(eng.store_state.max()) + 1
        self.register_buffer("store_ids", torch.arange(S))
        self.register_buffer("kind_map", torch.from_numpy(eng.store_kind.astype(np.int64)))
        self.register_buffer("state_map", torch.from_numpy(eng.store_state.astype(np.int64)))
        self.register_buffer("clust_map", torch.from_numpy(eng.store_cluster.astype(np.int64)))
        self.register_buffer("city_map", torch.from_numpy(eng.store_city.astype(np.int64)))
        # Precomputed (n_states, S) averaging matrix for exact state-level macro pooling!
        st_mat = np.zeros((self.n_states, S), dtype=np.float32)
        for st in range(self.n_states):
            m = eng.store_state == st
            if m.any():
                st_mat[st, m] = 1.0 / m.sum()
        self.register_buffer("state_pool", torch.from_numpy(st_mat))

        self.fam_emb = nn.Embedding(F_n, 16)
        self.store_emb = nn.Embedding(S, 12)
        self.ser_emb = nn.Embedding(S * F_n, 8)
        self.kind_emb = nn.Embedding(int(eng.store_kind.max()) + 1, 4)
        self.state_emb = nn.Embedding(self.n_states, 6)
        self.clust_emb = nn.Embedding(int(eng.store_cluster.max()) + 1, 6)
        self.city_emb = nn.Embedding(int(eng.store_city.max()) + 1, 6)
        self.dow_emb = nn.Embedding(7, 6)
        self.month_emb = nn.Embedding(12, 4)
        self.hor_emb = nn.Embedding(17, 6)

        # National Family Macro Encoder: sees mean/std across 54 stores + family/dow/month/horizon
        self.nat_enc = nn.Sequential(
            nn.Linear(n_ctx + 16 + 6 + 4 + 6 + 4 * S, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 72),
            nn.SiLU(),
        )
        self.nat_level_head = nn.Linear(72, 1)
        self.film = nn.Linear(72, 2 * d_model)

        # Per-store encoder (n_ser + n_ctx + embeddings)
        self.local_enc = nn.Sequential(
            nn.Linear(n_ser + n_ctx + 16 + 12 + 8 + 4 + 6 + 6 + 6 + 6, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.attn1 = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.ffn1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.SiLU(), nn.Dropout(0.05), nn.Linear(128, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.attn2 = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.ffn2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 112), nn.SiLU(), nn.Dropout(0.05), nn.Linear(112, d_model))

        self.state_macro_head = nn.Linear(d_model, 1)
        self.dev_head = nn.Linear(d_model, 1)
        self.occ_head = nn.Linear(d_model, 1)
        self.skip = nn.Linear(n_ser, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x_ser, x_ctx, fam_id, dow_id, mon_id, hor_id):
        # x_ser: (B, 54, n_ser), x_ctx: (B, 54, n_ctx)
        B, S, _ = x_ser.shape
        fe = self.fam_emb(fam_id)  # (B, 16)
        he = self.hor_emb(hor_id.clamp(0, 16))
        # Key per-store summary channels for National Family Macro: [mu_anchor(0), m7-mu(1), p_t(30), p_t-p_o28(31)]
        open_w = x_ser[:, :, -1].clamp(0.0, 1.0)  # (B, S) causal open-store mask
        open_den = open_w.sum(dim=1, keepdim=True).clamp_min(1.0)
        sel = x_ser[:, :, [0, 1, 30, 31]].flatten(1)  # (B, 4*54)
        nat_ctx = self.nat_enc(torch.cat([x_ctx.mean(dim=1), fe, self.dow_emb(dow_id), self.month_emb(mon_id), he, sel], dim=-1))
        base_nat_mean = (x_ser[:, :, 0] * open_w).sum(dim=1) / open_den.squeeze(1)  # (B,)
        nat_mean = base_nat_mean + self.nat_level_head(nat_ctx).squeeze(-1)
        gamma, beta = self.film(nat_ctx).chunk(2, dim=-1)

        s_ids = self.store_ids[None, :].expand(B, -1)
        ser_ids = s_ids * self.F_n + fam_id[:, None]
        loc_in = torch.cat(
            [
                x_ser,
                x_ctx,
                fe[:, None, :].expand(-1, S, -1),
                he[:, None, :].expand(-1, S, -1),
                self.store_emb(s_ids),
                self.ser_emb(ser_ids),
                self.kind_emb(self.kind_map[None, :].expand(B, -1)),
                self.state_emb(self.state_map[None, :].expand(B, -1)),
                self.clust_emb(self.clust_map[None, :].expand(B, -1)),
                self.city_emb(self.city_map[None, :].expand(B, -1)),
            ],
            dim=-1,
        )
        h = self.local_enc(loc_in)
        h = h * (1.0 + 0.28 * torch.tanh(gamma)[:, None, :]) + beta[:, None, :]

        # 2-Layer Cross-Store Attention across all 54 stores!
        hn1 = self.norm1(h)
        h = h + self.attn1(hn1, hn1, hn1, need_weights=False)[0]
        h = h + self.ffn1(h)
        hn2 = self.norm2(h)
        h = h + self.attn2(hn2, hn2, hn2, need_weights=False)[0]
        h = h + self.ffn2(h)

        # State-level pooled family residual + open-store zero-centered store deviation!
        h_state = torch.einsum("ks,bsd->bkd", self.state_pool, h)  # (B, n_states, d)
        st_dev_all = self.state_macro_head(h_state).squeeze(-1)  # (B, n_states)
        st_dev = st_dev_all[:, self.state_map]  # (B, S)
        st_dev = st_dev - (st_dev * open_w).sum(dim=1, keepdim=True) / open_den

        sk = self.skip(x_ser)
        raw_dev = self.dev_head(h).squeeze(-1) + (sk[:, :, 1] - base_nat_mean[:, None])
        centered_dev = raw_dev - (raw_dev * open_w).sum(dim=1, keepdim=True) / open_den

        pos = F.softplus(nat_mean[:, None] + 0.5 * st_dev + centered_dev)
        occ_logit = self.occ_head(h).squeeze(-1) + sk[:, :, 0]
        return occ_logit, pos, nat_mean


def predict_v22_famdecomp_crossstore(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 2251,
    steps: int = 3800,
    n_days: int = 1200,
    batch_size: int = 32,
    threads: int = 4,
) -> np.ndarray:
    """Train Exact Mathematical Dual of #1 StoreDecomp (54-Store Cross-Store Attention + RawLagHoliday + EMA)."""
    torch.manual_seed(seed)
    pin_worker_threads(threads)
    rng = np.random.default_rng(seed)
    eng = _RawLagHolidayEngineV22(panel, data_dir, full_tx)

    lo_all = max(200, eng.cutoff - 1350)
    all_days = np.arange(lo_all, eng.cutoff)
    all_days = all_days[eng.opened[all_days].sum(axis=1) >= (eng.nstore // 2)]
    target_doy = float(eng.doy[min(eng.cutoff + 7, len(eng.doy) - 1)])
    doy_diff = np.minimum(np.abs(eng.doy[all_days] - target_doy), 365.25 - np.abs(eng.doy[all_days] - target_doy))
    rec_days = all_days[all_days >= max(lo_all, eng.cutoff - 260)]
    sea_days = all_days[(doy_diff <= 45.0) & (all_days < eng.cutoff - 120)]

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
    o_days = t_days - rng.integers(eng.h, size=len(t_days))

    D, S, F_n = len(t_days), eng.nstore, eng.nfam
    # Build compact float16 `(D*F, S, n_ser)` + `(D, S, n_ctx)` (~230 MB RAM total!)
    x0, _ = eng.featurize_block(o_days[:1], t_days[:1], np.array([0]))
    n_ser = 47
    n_ctx = x0.shape[-1] - n_ser - 8  # exclude the 8 cat cols at end
    X_ser_all = np.empty((D, F_n, S, n_ser), dtype=np.float16)
    X_ctx_days = np.empty((D, S, n_ctx), dtype=np.float32)

    t_flat = np.repeat(t_days, S)
    o_flat = np.repeat(o_days, S)
    s_flat = np.tile(np.arange(S), D)
    for d0 in range(0, D, 16):
        d1 = min(D, d0 + 16)
        sl = slice(d0 * S, d1 * S)
        xb, _ = eng.featurize_block(o_flat[sl], t_flat[sl], s_flat[sl])
        xb = xb.reshape(d1 - d0, S, F_n, -1)
        X_ser_all[d0:d1] = np.transpose(xb[:, :, :, :n_ser], (0, 2, 1, 3)).astype(np.float16)
        X_ctx_days[d0:d1] = xb[:, :, 0, n_ser : n_ser + n_ctx]

    X_ser_t = torch.from_numpy(X_ser_all.reshape(D * F_n, S, n_ser))
    X_ctx_t = torch.from_numpy(X_ctx_days)
    dow_t = torch.from_numpy(eng.dow[t_days].astype(np.int64))
    mon_t = torch.from_numpy(eng.month[t_days].astype(np.int64))
    hor_t = torch.from_numpy((t_days - o_days + 1).astype(np.int64))
    Y_t = torch.from_numpy(np.transpose(eng.log[t_days], (0, 2, 1)).reshape(D * F_n, S).astype(np.float32))
    V_t = torch.from_numpy(np.transpose(eng.valid[t_days], (0, 2, 1)).reshape(D * F_n, S).astype(np.float32))

    N = D * F_n
    net = _FamDecompCrossStoreNetV22(eng, n_ser, n_ctx, d_model=64)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        ix = torch.randint(N, (batch_size,))
        d_ix = ix // F_n
        f_ix = ix % F_n
        xs = X_ser_t[ix].float()
        xc = X_ctx_t[d_ix]
        yy, vv = Y_t[ix], V_t[ix]
        inc = (yy > 0).float()

        occ, pos, nat_mean = net(xs, xc, f_ix, dow_t[d_ix], mon_t[d_ix], hor_t[d_ix])
        pred = torch.sigmoid(occ) * pos
        v_sum = vv.sum().clamp_min(1.0)
        true_nat = (yy * vv).sum(dim=1) / vv.sum(dim=1).clamp_min(1.0)

        fit_l = ((pred - yy).square() * vv).sum() / v_sum
        occ_l = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * vv).sum() / v_sum
        pos_m = inc * vv
        sale_l = ((pos - yy).square() * pos_m).sum() / pos_m.sum().clamp_min(1.0)
        macro_l = (nat_mean - true_nat).square().mean()
        loss = fit_l + 0.22 * occ_l + 0.14 * sale_l + 0.18 * macro_l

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

    H = panel.horizon
    t_fut = np.repeat(np.arange(eng.cutoff, eng.cutoff + H), S)
    o_fut = np.full_like(t_fut, eng.cutoff)
    s_fut = np.tile(np.arange(S), H)
    xf, _ = eng.featurize_block(o_fut, t_fut, s_fut)
    xf = xf.reshape(H, S, F_n, -1)
    xs_f = torch.from_numpy(np.transpose(xf[:, :, :, :n_ser], (0, 2, 1, 3)).astype(np.float32).copy())
    xc_f = torch.from_numpy(xf[:, :, 0, n_ser : n_ser + n_ctx].astype(np.float32).copy())

    out_hsf = np.zeros((H, S, F_n), dtype=np.float32)
    fam_all = torch.arange(F_n, dtype=torch.long)
    with torch.inference_mode():
        for h_i in range(H):
            d_abs = eng.cutoff + h_i
            c_rep = xc_f[h_i : h_i + 1].expand(F_n, -1, -1)
            dow_rep = torch.full((F_n,), int(eng.dow[d_abs]), dtype=torch.long)
            mon_rep = torch.full((F_n,), int(eng.month[d_abs]), dtype=torch.long)
            hor_rep = torch.full((F_n,), h_i + 1, dtype=torch.long)
            occ, pos, _ = net(xs_f[h_i], c_rep, fam_all, dow_rep, mon_rep, hor_rep)
            out_hsf[h_i] = (torch.sigmoid(occ) * pos).clamp(0.0, 18.0).numpy().T
    return np.expm1(out_hsf).reshape(H, S * F_n)

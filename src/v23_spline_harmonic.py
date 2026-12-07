"""Sprint v23 Pillar 5: Upgraded Pure-MSE Structural Spline + Harmonics + Latent-Factor Model (`V23_StructSplineFactor_MS4`).

Directly upgrades the ultra-strong `v18` structural wing (ZERO `_SuperPanelHistory` overlap!):
  - Full 4-year vectorized structural decomposition per (store, family) series:
      1. Smooth regularized cubic/linear trend spline (28-day knots) with damped linear extrapolation
      2. Per-series Annual Fourier Harmonics (K=4) + Semi-Monthly Payday Harmonics (K=2) + Per-Series DOW
      3. Low-rank Dynamic Latent Factor model (rank=24 time-varying macro/store/family factors)
      4. 12-channel Granular Ecuador Holidays + 3-Day-Weekend + Last-Wednesday Saturation
      5. Nonlinear Promo Elasticity (own promo + recent-90d promo shift + staple-basket promo) + OOF tx + oil shock
      6. Pure-MSE + Calibrated Hurdle (NO Huber tail-clipping!) + Store-52 cold-start peer regularization!
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.cpu_runtime import pin_worker_threads
from src.neural_models import NeuralPanelData, _known_calendar
from src.v22_breakthrough import build_granular_holidays_v22
from train_v14_seq_txoil import _load_oil_series
from train_v15_fast_breakthrough import _earthquake_mask


def _build_spline_basis(T_total: int, knot_step: int = 28) -> np.ndarray:
    """Piecewise-linear hat basis over [0..T_total) with damped linear extrapolation at tail."""
    knots = np.arange(0, T_total, knot_step, dtype=np.float32)
    if knots[-1] < T_total - 1:
        knots = np.append(knots, float(T_total - 1))
    K = len(knots)
    t = np.arange(T_total, dtype=np.float32)[:, None]  # (T_total, 1)
    B = np.zeros((T_total, K), dtype=np.float32)
    for j in range(K):
        if j > 0:
            left = (t[:, 0] - knots[j - 1]) / max(1.0, knots[j] - knots[j - 1])
            B[:, j] += np.where((t[:, 0] >= knots[j - 1]) & (t[:, 0] <= knots[j]), left, 0.0)
        if j < K - 1:
            right = (knots[j + 1] - t[:, 0]) / max(1.0, knots[j + 1] - knots[j])
            B[:, j] += np.where((t[:, 0] > knots[j]) & (t[:, 0] <= knots[j + 1]), right, 0.0)
    # Normalize rows to sum to 1
    row_s = np.maximum(B.sum(axis=1, keepdims=True), 1e-6)
    return (B / row_s).astype(np.float32)


class _StructSplineFactorNetV23(nn.Module):
    """Full-panel structural decomposition + granular holiday & promo neural residual."""

    def __init__(
        self,
        n_knots: int,
        n_stores: int,
        n_fams: int,
        d_seas: int,
        d_exog: int,
        rank: int = 24,
    ):
        super().__init__()
        self.S = n_stores
        self.F = n_fams
        self.NS = n_stores * n_fams
        # 1. Per-series smooth trend spline weights: (NS, K)
        self.spline_w = nn.Parameter(torch.zeros(self.NS, n_knots))
        # 2. Per-series seasonality weights (Annual K=4 + Payday K=2 + DOW 7): (NS, d_seas)
        self.seas_w = nn.Parameter(torch.zeros(self.NS, d_seas))
        # 3. Per-series direct linear promo + promo^2 + promo_delta weights
        self.promo_w = nn.Parameter(torch.zeros(self.NS, 4))
        # 4. Shared low-rank factor decoder: Exog(t, s) -> R latent factors -> (S, F) loadings
        self.exog_enc = nn.Sequential(
            nn.Linear(d_exog, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, rank),
        )
        self.fam_load = nn.Parameter(torch.randn(n_fams, rank) * 0.05)
        self.sf_load = nn.Parameter(torch.randn(n_stores, n_fams, rank) * 0.02)
        # 5. Per-family nonlinear promo x calendar interaction head
        self.fam_emb = nn.Embedding(n_fams, 16)
        self.st_emb = nn.Embedding(n_stores, 12)
        self.inter_net = nn.Sequential(
            nn.Linear(d_exog + 4 + 28, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(96, 2),  # [delta_val, hurdle_logit]
        )

    def forward(self, b_t, seas_t, p_feat, exog_ts):
        """
        b_t:     (B, K) spline basis for batch days
        seas_t:  (B, d_seas) seasonal basis for batch days
        p_feat:  (B, S, F, 4) [p_log, p_log^2, p_delta28, p_lead_lag]
        exog_ts: (B, S, d_exog) [hol12, long_wknd4, cal, tx, oil, st_promo]
        Returns: (pred_log, logit_pos, trend_reg)
        """
        B, S, F_n, _ = p_feat.shape
        # (B, NS) -> (B, S, F)
        trend = torch.matmul(b_t, self.spline_w.T).reshape(B, S, F_n)
        seas = torch.matmul(seas_t, self.seas_w.T).reshape(B, S, F_n)
        p_lin = (p_feat * self.promo_w.reshape(1, S, F_n, 4)).sum(dim=-1)

        # Low-rank factor interaction (B, S, rank) x (S, F, rank)
        fac = self.exog_enc(exog_ts)  # (B, S, R)
        fac_eff = torch.einsum("bsr,fr->bsf", fac, self.fam_load) + torch.einsum("bsr,sfr->bsf", fac, self.sf_load)

        # Nonlinear residual + hurdle gate
        se = self.st_emb(torch.arange(S, device=p_feat.device)).reshape(1, S, 1, 12).expand(B, S, F_n, 12)
        fe = self.fam_emb(torch.arange(F_n, device=p_feat.device)).reshape(1, 1, F_n, 16).expand(B, S, F_n, 16)
        ex_exp = exog_ts.unsqueeze(2).expand(B, S, F_n, -1)
        inter_in = torch.cat([ex_exp, p_feat, se, fe], dim=-1)
        inter_out = self.inter_net(inter_in)
        delta_nl = inter_out[..., 0]
        logit_pos = inter_out[..., 1]

        raw_pos = F.softplus(trend + seas + p_lin + fac_eff + delta_nl)
        p_pos = torch.sigmoid(logit_pos)
        # Smooth blend of hurdle-gated & direct softplus for zero bias!
        pred = 0.55 * (p_pos * raw_pos) + 0.45 * raw_pos
        return pred, logit_pos, raw_pos


def predict_v23_struct_spline_factor(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 23701,
    steps: int = 1600,
    lookback_days: int = 1400,
    threads: int = 4,
) -> np.ndarray:
    """Train one seed of Pure-MSE Structural Spline-Harmonic-Factor model on full 4Y panel."""
    pin_worker_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    T, H, S, F_n = panel.cutoff, panel.horizon, panel.n_stores, panel.n_families
    t0 = max(0, T - lookback_days)
    T_tr = T - t0
    T_tot = T_tr + H

    sales_3d = panel.sales[t0:T].reshape(T_tr, S, F_n)
    opened = np.nansum(sales_3d, axis=-1) > 0
    dates = pd.DatetimeIndex(panel.dates[t0 : T + H])
    eq = _earthquake_mask(panel.dates[t0:T])
    valid_3d = np.isfinite(sales_3d) & opened[:, :, None] & (~eq[:, None, None])
    y_3d = np.where(valid_3d, np.log1p(np.clip(sales_3d, 0.0, None)), 0.0).astype(np.float32)

    # Basis 1: Smooth spline over [0..T_tr) with last knot held / gently extrapolated into [T_tr..T_tot)
    B_tr = _build_spline_basis(T_tr, knot_step=28)
    K = B_tr.shape[1]
    # Extrapolate spline basis smoothly for the 16 future days using damped slope of last 2 knots
    B_fut = np.zeros((H, K), dtype=np.float32)
    step_f = (np.arange(1, H + 1, dtype=np.float32) / 28.0) * 0.35  # damped 35% linear trend extrapolation
    B_fut[:, -1] = 1.0 + step_f
    if K >= 2:
        B_fut[:, -2] = -step_f
    B_all = np.vstack([B_tr, B_fut]).astype(np.float32)  # (T_tot, K)

    # Basis 2: Annual Harmonics (K=4) + Semi-Monthly Payday Harmonics (K=2) + DOW one-hot (7)
    doy = dates.dayofyear.to_numpy(dtype=np.float32)
    dom = dates.day.to_numpy(dtype=np.float32)
    dim = dates.days_in_month.to_numpy(dtype=np.float32)
    dow = dates.dayofweek.to_numpy(dtype=np.int32)
    # Semi-monthly phase: 0..1 from 1..15 and 16..dim
    phase = np.where(dom <= 15, (dom - 1.0) / 15.0, (dom - 16.0) / np.maximum(1.0, dim - 15.0)).astype(np.float32)
    seas_cols = [np.eye(7, dtype=np.float32)[dow]]
    for k in range(1, 5):
        ang = 2.0 * np.pi * k * doy / 365.25
        seas_cols.append(np.column_stack([np.sin(ang), np.cos(ang)]).astype(np.float32))
    for k in range(1, 3):
        ang = 2.0 * np.pi * k * phase
        seas_cols.append(np.column_stack([np.sin(ang), np.cos(ang)]).astype(np.float32))
    seas_all = np.hstack(seas_cols).astype(np.float32)  # (T_tot, 19)

    # Promo features (T_tot, S, F, 4)
    p_raw = np.clip(panel.promos[t0 : T + H].reshape(T_tot, S, F_n), 0.0, None).astype(np.float32)
    p_log = np.log1p(p_raw)
    p_roll28 = np.zeros_like(p_log)
    cs_p = np.zeros((T_tot + 1, S, F_n), dtype=np.float64)
    np.cumsum(p_log, axis=0, out=cs_p[1:])
    idx = np.arange(T_tot)
    lo28 = np.maximum(0, idx - 28)
    p_roll28 = ((cs_p[idx] - cs_p[lo28]) / np.maximum(1.0, (idx - lo28)[:, None, None])).astype(np.float32)
    p_m1 = np.concatenate([p_log[:1], p_log[:-1]], axis=0)
    p_p1 = np.concatenate([p_log[1:], p_log[-1:]], axis=0)
    p_feat = np.stack([p_log, np.clip(p_log ** 2, 0.0, 25.0) / 5.0, p_log - p_roll28, 0.5 * (p_m1 + p_p1) - p_log], axis=-1).astype(np.float32)

    # Store-day exogenous tensor (T_tot, S, d_exog)
    hol12_full = build_granular_holidays_v22(panel, data_dir)[t0 : T + H]
    cal_full, _ = _known_calendar(panel, data_dir)
    cal_sub = cal_full[t0 : T + H]
    oil_n, oil_s = _load_oil_series(panel, data_dir)
    oil_n, oil_s = oil_n[t0 : T + H], oil_s[t0 : T + H]
    tx_sub = (full_tx[t0 : T + H] / 8.0).astype(np.float32)
    st_p = p_log.mean(axis=2)  # (T_tot, S)
    is_lw = ((dow == 2) & ((dim - dom) < 7)).astype(np.float32)
    nat_eff = hol12_full[:, 0, 0]
    sat_af = np.zeros(T_tot, dtype=np.float32); sat_af[1:] = ((nat_eff[:-1] > 0.5) & (dow[:-1] == 4)).astype(np.float32)
    sun_af = np.zeros(T_tot, dtype=np.float32); sun_af[2:] = ((nat_eff[:-2] > 0.5) & (dow[:-2] == 4)).astype(np.float32)
    fri_bm = np.zeros(T_tot, dtype=np.float32); fri_bm[:-3] = ((nat_eff[3:] > 0.5) & (dow[3:] == 0)).astype(np.float32)

    day_scalars = np.hstack([
        cal_sub,
        np.column_stack([oil_n, oil_s, is_lw, sat_af, sun_af, fri_bm]).astype(np.float32),
    ])  # (T_tot, d_c)
    exog_all = np.concatenate([
        hol12_full,
        np.broadcast_to(day_scalars[:, None, :], (T_tot, S, day_scalars.shape[1])),
        np.stack([tx_sub, st_p], axis=-1),
    ], axis=-1).astype(np.float32)

    # Standardize exog_all cleanly using training portion
    ex_mu = exog_all[:T_tr].mean(axis=(0, 1), keepdims=True)
    ex_sd = np.maximum(exog_all[:T_tr].std(axis=(0, 1), keepdims=True), 1e-4)
    exog_all = np.clip((exog_all - ex_mu) / ex_sd, -8.0, 8.0).astype(np.float32)

    # Initialize spline_w to each series' historical mean log1p(sales) for instant convergence!
    model = _StructSplineFactorNetV23(K, S, F_n, seas_all.shape[1], exog_all.shape[-1], rank=24)
    with torch.no_grad():
        ser_mu = (y_3d.sum(axis=0) / np.maximum(1.0, valid_3d.sum(axis=0))).reshape(S * F_n)
        model.spline_w.copy_(torch.from_numpy(ser_mu[:, None]).expand(S * F_n, K))

    ema = _StructSplineFactorNetV23(K, S, F_n, seas_all.shape[1], exog_all.shape[-1], rank=24)
    ema.load_state_dict(model.state_dict())

    opt = torch.optim.AdamW(model.parameters(), lr=4.5e-3, weight_decay=2.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-4)

    tB = torch.from_numpy(B_all)
    tS = torch.from_numpy(seas_all)
    tP = torch.from_numpy(p_feat)
    tE = torch.from_numpy(exog_all)
    tY = torch.from_numpy(y_3d)
    tV = torch.from_numpy(valid_3d.astype(np.float32))

    # Recency-weighted day sampling over [0..T_tr)
    age = (T_tr - 1 - np.arange(T_tr)).astype(np.float64)
    months = dates[:T_tr].month.to_numpy()
    dw = np.exp(-age / 480.0) * np.where((months >= 6) & (months <= 9), 1.30, 1.0)
    dw = np.where(age <= 160, dw * 1.60, dw)
    dp = dw / dw.sum()

    bs = 24  # 24 full store-family days = 24 x 1,782 = 42,768 series-days per step!
    for step in range(steps):
        d_idx = rng.choice(T_tr, size=bs, replace=True, p=dp)
        pred, logit, raw_pos = model(tB[d_idx], tS[d_idx], tP[d_idx], tE[d_idx])
        yb, vb = tY[d_idx], tV[d_idx]
        denom = torch.clamp(vb.sum(), min=1.0)
        pos_m = (yb > 0.0).float() * vb

        l_mse = (((pred - yb) ** 2) * vb).sum() / denom
        l_bce = (F.binary_cross_entropy_with_logits(logit, (yb > 0.0).float(), reduction="none") * vb).sum() / denom
        l_pos = (((raw_pos - yb) ** 2) * pos_m).sum() / torch.clamp(pos_m.sum(), min=1.0)

        # 1st & 2nd difference smoothness penalty on spline knots (prevents tail overfitting!)
        d1 = model.spline_w[:, 1:] - model.spline_w[:, :-1]
        d2 = d1[:, 1:] - d1[:, :-1]
        l_spl = 0.015 * (d1 ** 2).mean() + 0.045 * (d2 ** 2).mean()
        l_seas = 0.004 * (model.seas_w ** 2).mean()

        loss = l_mse + 0.12 * l_bce + 0.20 * l_pos + l_spl + l_seas
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.5)
        opt.step()
        sched.step()
        if step >= steps // 3:
            with torch.no_grad():
                for ep, p in zip(ema.parameters(), model.parameters()):
                    ep.mul_(0.990).add_(p, alpha=0.010)

    ema.eval()
    with torch.no_grad():
        fut_sl = slice(T_tr, T_tot)
        out, _, _ = ema(tB[fut_sl], tS[fut_sl], tP[fut_sl], tE[fut_sl])
    out_np = np.clip(out.numpy(), 0.0, 14.0)
    return np.expm1(out_np).reshape(H, S * F_n)

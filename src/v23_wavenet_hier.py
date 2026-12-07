"""Sprint v23 Pillar 4: Favorita 2nd-Place Gated Dilated WaveNet (`V23_WaveNetSeq91_MS4`)
+ Hierarchical Store-Day Level Forecaster (`V23_StoreDayLevel`).

100% ORTHOGONAL to `_SuperPanelHistoryV19/V20/V22`:
  1. `V23_WaveNetSeq91`: Ingests raw 91-day daily trajectories through Gated Dilated Causal Convolutions
     (`d=1, 2, 4, 8, 16, 28`, `tanh * sigmoid` gates + residual/skip sum) fused with a Joint 16-Day
     Future-Covariate Conv1D+SelfAttention Decoder! Directly models multi-day payday/holiday/promo waves.
  2. `V23_StoreDayLevel`: Dedicated top-down forecaster for smooth Store x Day mean-of-log-sales
     across the 32 non-SCHOOL families (`LGBM + CatBoost + Ridge`), enabling OOS-validated
     Hierarchical Store-Day Reconciliation (M5 / MinT-style drift correction)!
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from src.cpu_runtime import pin_worker_threads
from src.neural_models import NeuralPanelData, _cumulative, _known_calendar
from src.v22_breakthrough import build_granular_holidays_v22
from train_v14_seq_txoil import _load_oil_series


class _WaveNetSeqDataV23:
    """Raw 91-day sequence + 16-day future covariate tensor builder (ZERO _SuperPanelHistory code!)."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray, lookback: int = 91):
        self.T = panel.cutoff
        self.H = panel.horizon
        self.L = lookback
        self.S = panel.n_stores
        self.F = panel.n_families
        self.NS = self.S * self.F
        self.end = self.T + self.H

        sales_3d = panel.sales[: self.T].reshape(self.T, self.S, self.F)
        opened = np.nansum(sales_3d, axis=-1) > 0
        dates = pd.DatetimeIndex(panel.dates[: self.end])
        eq = (dates[: self.T] >= "2016-04-16") & (dates[: self.T] <= "2016-05-16")
        valid_3d = np.isfinite(sales_3d) & opened[:, :, None] & (~eq[:, None, None])
        log_3d = np.where(valid_3d, np.log1p(np.clip(sales_3d, 0.0, None)), 0.0).astype(np.float32)

        promo_3d = np.log1p(np.clip(panel.promos[: self.end].reshape(self.end, self.S, self.F), 0.0, None)).astype(np.float32)
        fam_promo = np.broadcast_to(promo_3d.mean(axis=1, keepdims=True), promo_3d.shape)
        store_promo = np.broadcast_to(promo_3d.mean(axis=2, keepdims=True), promo_3d.shape)

        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.st_type = pd.Categorical(meta["type"]).codes.astype(np.int64)
        self.st_state = pd.Categorical(meta["state"]).codes.astype(np.int64)
        self.n_types = int(self.st_type.max()) + 1
        self.n_states = int(self.st_state.max()) + 1

        self.tx = (full_tx[: self.end] / 8.0).astype(np.float32)
        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)
        self.cal, _ = _known_calendar(panel, data_dir)
        self.hol12 = build_granular_holidays_v22(panel, data_dir)
        self.dates = dates
        self.dow_oh = np.eye(7, dtype=np.float32)[dates.dayofweek.to_numpy()]

        self.log_2d = log_3d.reshape(self.T, self.NS)
        self.valid_2d = valid_3d.reshape(self.T, self.NS)
        self.promo_2d = promo_3d.reshape(self.end, self.NS)
        self.fp_2d = fam_promo.reshape(self.end, self.NS)
        self.sp_2d = store_promo.reshape(self.end, self.NS)
        self.cum_log = _cumulative(self.log_2d, 1)
        self.cum_val = _cumulative(self.valid_2d.astype(np.float32), 1)
        self.ser_store = np.repeat(np.arange(self.S, dtype=np.int64), self.F)
        self.ser_fam = np.tile(np.arange(self.F, dtype=np.int64), self.S)

    def make_batch(self, origins: np.ndarray, series: np.ndarray, with_targets: bool = True):
        L, H = self.L, self.H
        s_idx = self.ser_store[series]
        f_idx = self.ser_fam[series]

        t_past = origins[:, None] - L + np.arange(L)[None, :]
        ser_p = series[:, None]
        st_p = s_idx[:, None]

        y_p = self.log_2d[t_past, ser_p]
        v_p = self.valid_2d[t_past, ser_p].astype(np.float32)
        mu28 = (y_p[:, -28:] * v_p[:, -28:]).sum(axis=1, keepdims=True) / np.maximum(1.0, v_p[:, -28:].sum(axis=1, keepdims=True))
        p_p = self.promo_2d[t_past, ser_p]
        p28 = p_p[:, -28:].mean(axis=1, keepdims=True)
        tx_p = self.tx[t_past, st_p]
        tx28 = tx_p[:, -28:].mean(axis=1, keepdims=True)

        x_past = np.concatenate(
            [
                np.stack(
                    [
                        y_p - mu28, y_p, v_p, (y_p > 0.0).astype(np.float32),
                        p_p, p_p - p28, self.fp_2d[t_past, ser_p], self.sp_2d[t_past, ser_p],
                        tx_p, tx_p - tx28, self.oil_shock[t_past],
                    ],
                    axis=-1,
                ),
                self.dow_oh[t_past],
                self.hol12[t_past, st_p, :4],
            ],
            axis=-1,
        ).astype(np.float32)  # (B, L=91, 22)

        t_fut = origins[:, None] + np.arange(H)[None, :]
        p_f = self.promo_2d[t_fut, ser_p]
        tx_f = self.tx[t_fut, st_p]

        # Exact YoY same-DOW anchor (t - 364, centered by mu28)
        idx364 = np.maximum(0, t_fut - 364)
        e364 = np.maximum(0, t_fut - 364 + 4)
        l364 = np.maximum(0, e364 - 7)
        c364 = self.cum_val[e364, ser_p] - self.cum_val[l364, ser_p]
        y364_7 = np.where(c364 >= 2.0, (self.cum_log[e364, ser_p] - self.cum_log[l364, ser_p]) / np.maximum(1.0, c364) - mu28, 0.0)
        y364_pt = np.where((t_fut >= 364) & self.valid_2d[idx364, ser_p], self.log_2d[idx364, ser_p] - mu28, y364_7)
        h_grid = np.broadcast_to((np.arange(1, H + 1, dtype=np.float32) / 16.0)[None, :], t_fut.shape)

        x_fut = np.concatenate(
            [
                np.stack(
                    [
                        p_f, p_f - p28, self.fp_2d[t_fut, ser_p], self.sp_2d[t_fut, ser_p],
                        tx_f, tx_f - tx28, self.oil_norm[t_fut], self.oil_shock[t_fut],
                        y364_7, y364_pt, h_grid,
                    ],
                    axis=-1,
                ),
                self.dow_oh[t_fut],
                self.cal[t_fut],
                self.hol12[t_fut, st_p],
            ],
            axis=-1,
        ).astype(np.float32)  # (B, H=16, D_fut)

        mu_out = mu28.squeeze(-1).astype(np.float32)
        if not with_targets:
            return x_past, x_fut, mu_out, s_idx, f_idx, self.st_type[s_idx], self.st_state[s_idx]
        y_fut = self.log_2d[t_fut, ser_p].astype(np.float32)
        v_fut = self.valid_2d[t_fut, ser_p].astype(np.float32)
        return x_past, x_fut, mu_out, s_idx, f_idx, self.st_type[s_idx], self.st_state[s_idx], y_fut, v_fut


class _GatedWaveNetBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.08):
        super().__init__()
        self.pad = 2 * dilation  # kernel_size=3 causal padding
        self.conv_f = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.conv_g = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.res_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.skip_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, C, L)
        xp = F.pad(x, (self.pad, 0))
        z = torch.tanh(self.conv_f(xp)) * torch.sigmoid(self.conv_g(xp))
        z = self.drop(z)
        res = self.norm(x + self.res_proj(z))
        skip = self.skip_proj(z)
        return res, skip


class _WaveNetSeq16NetV23(nn.Module):
    """Gated Dilated Causal WaveNet Encoder + Joint 16-Day Future Attention Decoder."""

    def __init__(self, d_past: int, d_fut: int, n_stores: int, n_fams: int, n_types: int, n_states: int, ch: int = 80):
        super().__init__()
        self.s_emb = nn.Embedding(n_stores, 12)
        self.f_emb = nn.Embedding(n_fams, 12)
        self.tp_emb = nn.Embedding(n_types, 4)
        self.st_emb = nn.Embedding(n_states, 6)
        self.in_conv = nn.Conv1d(d_past, ch, kernel_size=1)
        self.blocks = nn.ModuleList([_GatedWaveNetBlock(ch, d) for d in (1, 2, 4, 8, 16, 28)])
        # Multi-scale temporal summary: last step + last-7d mean + last-28d mean + skip sum!
        self.enc_out = nn.Sequential(
            nn.Linear(ch * 3 + 34, ch * 2),
            nn.LayerNorm(ch * 2),
            nn.SiLU(),
        )
        self.fut_proj = nn.Sequential(
            nn.Linear(d_fut + ch * 2, ch),
            nn.LayerNorm(ch),
            nn.SiLU(),
        )
        # Joint 16-day temporal mixing across the entire forecast horizon!
        self.fut_conv = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.fut_attn_ln = nn.LayerNorm(ch)
        self.fut_attn = nn.MultiheadAttention(ch, num_heads=4, dropout=0.08, batch_first=True)
        self.fut_ffn = nn.Sequential(
            nn.LayerNorm(ch),
            nn.Linear(ch, ch * 2),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(ch * 2, ch),
        )
        self.head_delta = nn.Linear(ch, 1)
        self.head_logit = nn.Linear(ch, 1)
        self.head_pos = nn.Linear(ch, 1)

    def forward(self, x_past, x_fut, mu28, s_id, f_id, tp_id, st_id):
        # x_past: (B, L, d_past) -> (B, C, L)
        h = self.in_conv(x_past.transpose(1, 2))
        skip_sum = torch.zeros_like(h)
        for blk in self.blocks:
            h, sk = blk(h)
            skip_sum = skip_sum + sk
        sk = F.silu(skip_sum)
        # Multi-scale readout at origin: last step, 7d pool, 28d pool
        e_last = sk[:, :, -1]
        e_7 = sk[:, :, -7:].mean(dim=-1)
        e_28 = sk[:, :, -28:].mean(dim=-1)
        emb = torch.cat([self.s_emb(s_id), self.f_emb(f_id), self.tp_emb(tp_id), self.st_emb(st_id)], dim=-1)
        ctx = self.enc_out(torch.cat([e_last, e_7, e_28, emb], dim=-1))  # (B, 2*ch)

        H = x_fut.shape[1]
        z = self.fut_proj(torch.cat([x_fut, ctx.unsqueeze(1).expand(-1, H, -1)], dim=-1))
        z = z + F.silu(self.fut_conv(z.transpose(1, 2)).transpose(1, 2))
        zn = self.fut_attn_ln(z)
        ao, _ = self.fut_attn(zn, zn, zn, need_weights=False)
        z = z + ao
        z = z + self.fut_ffn(z)

        logit = self.head_logit(z).squeeze(-1)
        p_pos = torch.sigmoid(logit)
        base = mu28.unsqueeze(1)
        pos_val = F.softplus(base + self.head_pos(z).squeeze(-1))
        dir_val = F.softplus(base + self.head_delta(z).squeeze(-1))
        pred = 0.50 * (p_pos * pos_val) + 0.50 * dir_val
        return pred, logit, pos_val


def predict_v23_wavenet_seq91(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 23501,
    steps: int = 3200,
    threads: int = 4,
) -> np.ndarray:
    """Train one seed of Gated Dilated WaveNet (91d raw sequence -> 16d joint output)."""
    pin_worker_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    data = _WaveNetSeqDataV23(panel, data_dir, full_tx, lookback=91)
    T, H, NS = data.T, data.H, data.NS

    # Origin pool: must have >= 91d history AND H=16 future ground truth days
    min_o = max(92, T - 1200)
    max_o = T - H
    orig_pool = np.arange(min_o, max_o + 1)
    months = data.dates[orig_pool].month.to_numpy()
    age = (max_o - orig_pool).astype(np.float64)
    w = np.exp(-age / 480.0) * np.where((months >= 6) & (months <= 9), 1.35, 1.0)
    w = np.where(age <= 160, w * 1.45, w)
    orig_p = w / w.sum()

    # Probe batch shapes
    xp0, xf0, *_ = data.make_batch(np.array([max_o]), np.array([0]), with_targets=False)
    model = _WaveNetSeq16NetV23(xp0.shape[-1], xf0.shape[-1], data.S, data.F, data.n_types, data.n_states, ch=80)
    ema = _WaveNetSeq16NetV23(xp0.shape[-1], xf0.shape[-1], data.S, data.F, data.n_types, data.n_states, ch=80)
    ema.load_state_dict(model.state_dict())

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.2e-4)

    bs = 128
    for step in range(steps):
        o_b = rng.choice(orig_pool, size=bs, replace=True, p=orig_p)
        ser_b = rng.integers(0, NS, size=bs)
        xp, xf, mu28, s_id, f_id, tp_id, st_id, y_f, v_f = data.make_batch(o_b, ser_b, with_targets=True)
        pred, logit, pos_v = model(
            torch.from_numpy(xp), torch.from_numpy(xf), torch.from_numpy(mu28),
            torch.from_numpy(s_id), torch.from_numpy(f_id), torch.from_numpy(tp_id), torch.from_numpy(st_id),
        )
        yt = torch.from_numpy(y_f)
        vt = torch.from_numpy(v_f)
        denom = torch.clamp(vt.sum(), min=1.0)
        pos_m = (yt > 0.0).float() * vt

        # Direct 16-day MSE + Hurdle BCE + Conditional Positive MSE + 16-day Window Mean Loss
        l_mse = (((pred - yt) ** 2) * vt).sum() / denom
        l_bce = (F.binary_cross_entropy_with_logits(logit, (yt > 0.0).float(), reduction="none") * vt).sum() / denom
        l_pos = (((pos_v - yt) ** 2) * pos_m).sum() / torch.clamp(pos_m.sum(), min=1.0)
        # Window-mean coherence loss reduces horizon drift!
        w_cnt = torch.clamp(vt.sum(dim=1), min=1.0)
        mean_p = (pred * vt).sum(dim=1) / w_cnt
        mean_y = (yt * vt).sum(dim=1) / w_cnt
        l_win = ((mean_p - mean_y) ** 2).mean()

        loss = l_mse + 0.14 * l_bce + 0.25 * l_pos + 0.12 * l_win
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if step >= steps // 3:
            with torch.no_grad():
                for ep, p in zip(ema.parameters(), model.parameters()):
                    ep.mul_(0.992).add_(p, alpha=0.008)

    # Predict all NS=1782 series at origin = T
    ema.eval()
    all_ser = np.arange(NS, dtype=np.int64)
    all_o = np.full(NS, T, dtype=np.int64)
    preds = np.zeros((NS, H), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, NS, 256):
            sl = slice(i, min(NS, i + 256))
            xp, xf, mu28, s_id, f_id, tp_id, st_id = data.make_batch(all_o[sl], all_ser[sl], with_targets=False)
            out, _, _ = ema(
                torch.from_numpy(xp), torch.from_numpy(xf), torch.from_numpy(mu28),
                torch.from_numpy(s_id), torch.from_numpy(f_id), torch.from_numpy(tp_id), torch.from_numpy(st_id),
            )
            preds[sl] = np.clip(out.numpy(), 0.0, 14.0)
    # Transpose (NS, H) -> (H, NS)
    return np.expm1(preds.T)


def predict_v23_store_day_level(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    n_jobs: int = 16,
) -> np.ndarray:
    """Predict ultra-smooth Store x Day mean(log1p(sales)) over the 32 non-SCHOOL families!

    Returns shape (H, S) predicted mean log1p(sales) per (horizon day, store) for hierarchical reconciliation.
    """
    T, H, S, F_n = panel.cutoff, panel.horizon, panel.n_stores, panel.n_families
    end = T + H
    sch_idx = list(panel.families).index("SCHOOL AND OFFICE SUPPLIES")
    ns_mask = np.arange(F_n) != sch_idx

    sales_3d = panel.sales[:T].reshape(T, S, F_n)
    opened = np.nansum(sales_3d, axis=-1) > 0
    dates = pd.DatetimeIndex(panel.dates[:end])
    eq = (dates[:T] >= "2016-04-16") & (dates[:T] <= "2016-05-16")
    valid = opened & (~eq[:, None])
    y_32 = np.log1p(np.clip(np.nan_to_num(sales_3d[:, :, ns_mask], nan=0.0), 0.0, None)).mean(axis=2).astype(np.float32)  # (T, S)
    y_32 = np.where(valid, y_32, 0.0)

    p_32 = np.log1p(np.clip(panel.promos[:end].reshape(end, S, F_n)[:, :, ns_mask], 0.0, None)).mean(axis=2).astype(np.float32)
    tx = full_tx[:end].astype(np.float32)
    cal, _ = _known_calendar(panel, data_dir)
    hol12 = build_granular_holidays_v22(panel, data_dir)
    oil_norm, oil_shock = _load_oil_series(panel, data_dir)
    dow = dates.dayofweek.to_numpy(dtype=np.int32)
    dom = dates.day.to_numpy(dtype=np.int32)
    dim = dates.days_in_month.to_numpy(dtype=np.int32)
    is_lw = ((dow == 2) & ((dim - dom) < 7)).astype(np.float32)

    cy = _cumulative(y_32, 1)
    cv = _cumulative(valid.astype(np.float32), 1)
    cp = _cumulative(p_32, 1)
    ctx = _cumulative(tx, 1)
    dow_cy = np.zeros((7, T + 1, S), dtype=np.float64)
    dow_cv = np.zeros((7, T + 1, S), dtype=np.float64)
    for d in range(7):
        m = (dow[:T] == d)[:, None] & valid
        dow_cy[d] = _cumulative(np.where(m, y_32, 0.0), 1)
        dow_cv[d] = _cumulative(m.astype(np.float32), 1)

    def _feat(o_idx, t_idx, s_idx):
        td = dow[t_idx]
        lo7, lo14, lo28, lo56 = np.maximum(0, o_idx - 7), np.maximum(0, o_idx - 14), np.maximum(0, o_idx - 28), np.maximum(0, o_idx - 56)
        m7 = (cy[o_idx, s_idx] - cy[lo7, s_idx]) / np.maximum(1.0, cv[o_idx, s_idx] - cv[lo7, s_idx])
        m14 = (cy[o_idx, s_idx] - cy[lo14, s_idx]) / np.maximum(1.0, cv[o_idx, s_idx] - cv[lo14, s_idx])
        m28 = (cy[o_idx, s_idx] - cy[lo28, s_idx]) / np.maximum(1.0, cv[o_idx, s_idx] - cv[lo28, s_idx])
        m56 = (cy[o_idx, s_idx] - cy[lo56, s_idx]) / np.maximum(1.0, cv[o_idx, s_idx] - cv[lo56, s_idx])
        dc28 = dow_cv[td, o_idx, s_idx] - dow_cv[td, lo28, s_idx]
        d28 = np.where(dc28 >= 1.0, (dow_cy[td, o_idx, s_idx] - dow_cy[td, lo28, s_idx]) / np.maximum(1.0, dc28), m28)
        dc56 = dow_cv[td, o_idx, s_idx] - dow_cv[td, lo56, s_idx]
        d56 = np.where(dc56 >= 1.0, (dow_cy[td, o_idx, s_idx] - dow_cy[td, lo56, s_idx]) / np.maximum(1.0, dc56), m56)
        base = (0.65 * d28 + 0.35 * d56).astype(np.float32)

        p_now = p_32[t_idx, s_idx]
        p_o28 = (cp[o_idx, s_idx] - cp[lo28, s_idx]) / np.maximum(1.0, o_idx - lo28)
        tx_now = tx[t_idx, s_idx]
        tx_o28 = (ctx[o_idx, s_idx] - ctx[lo28, s_idx]) / np.maximum(1.0, o_idx - lo28)
        e364, l364 = np.maximum(0, t_idx - 364 + 4), np.maximum(0, np.maximum(0, t_idx - 364 + 4) - 7)
        eo364, lo364 = np.maximum(0, o_idx - 364), np.maximum(0, np.maximum(0, o_idx - 364) - 28)
        cly = cv[e364, s_idx] - cv[l364, s_idx]
        clyo = cv[eo364, s_idx] - cv[lo364, s_idx]
        yoy_d = np.where((o_idx >= 400) & (cly >= 2) & (clyo >= 5), (cy[e364, s_idx] - cy[l364, s_idx]) / np.maximum(1.0, cly) - (cy[eo364, s_idx] - cy[lo364, s_idx]) / np.maximum(1.0, clyo), 0.0)

        X = np.column_stack([
            base, m7 - base, m14 - base, m28 - base, m56 - base, m7 - m28, d28 - d56,
            p_now, p_now - p_o28, tx_now, tx_now - tx_o28, yoy_d,
            oil_norm[t_idx], oil_shock[t_idx], (t_idx - o_idx + 1).astype(np.float32),
            td.astype(np.float32), dom[t_idx].astype(np.float32), is_lw[t_idx], s_idx.astype(np.float32),
        ]).astype(np.float32)
        X = np.hstack([X, np.eye(7, dtype=np.float32)[td], cal[t_idx], hol12[t_idx, s_idx]]).astype(np.float32)
        return X, base

    rng = np.random.default_rng(2361)
    days = np.arange(max(60, T - 730), T)
    t_list, o_list, s_list = [], [], []
    for _ in range(3):
        tg = np.repeat(days, S)
        sg = np.tile(np.arange(S), len(days))
        og = tg - rng.integers(0, H, size=len(tg))
        ok = (og >= 56) & valid[tg, sg]
        t_list.append(tg[ok]); o_list.append(og[ok]); s_list.append(sg[ok])
    t_tr, o_tr, s_tr = np.concatenate(t_list), np.concatenate(o_list), np.concatenate(s_list)
    X_tr, base_tr = _feat(o_tr, t_tr, s_tr)
    y_tr = (y_32[t_tr, s_tr] - base_tr).astype(np.float32)
    sw = np.exp(-(T - t_tr).astype(np.float32) / 360.0)

    t_te = np.repeat(np.arange(T, end), S)
    s_te = np.tile(np.arange(S), H)
    o_te = np.full_like(t_te, T)
    X_te, base_te = _feat(o_te, t_te, s_te)

    # Ensemble of LGBM + CatBoost + Ridge on smooth store-day residual!
    lgb = LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=35, subsample=0.82, colsample_bytree=0.75, reg_lambda=8.0, random_state=2362, n_jobs=n_jobs, verbose=-1)
    lgb.fit(X_tr, y_tr, sample_weight=sw)
    p_lgb = base_te + lgb.predict(X_te)

    cb = CatBoostRegressor(iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=10.0, random_seed=2363, thread_count=min(8, n_jobs), verbose=0)
    cb.fit(X_tr, y_tr, sample_weight=sw)
    p_cb = base_te + cb.predict(X_te)

    sc = StandardScaler()
    rd = Ridge(alpha=500.0)
    rd.fit(np.clip(sc.fit_transform(X_tr), -8, 8), y_tr, sample_weight=sw)
    p_rd = base_te + rd.predict(np.clip(sc.transform(X_te), -8, 8))

    pred = (0.45 * p_lgb + 0.45 * p_cb + 0.10 * p_rd).reshape(H, S)
    return pred

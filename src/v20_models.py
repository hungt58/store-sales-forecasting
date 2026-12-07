"""Sprint v20 Truly Orthogonal Model Suite (ZERO overlap with _SuperPanelHistoryV19!):
1. Neural_V20_DeepSeq2H: 84-day raw sequence Multi-Scale Dilated ResTCN (d=1,2,4,7,14) + GRU +
   Multi-Lag Weekly/Biweekly Past-State Lookup + Cross-Horizon Attention Decoder + repair_panel_v19 + EQ + OOF tx + EMA.
2. Neural_V20_DualSplineFactor: Dual-Scale Structural Spline-Factor (Slow 42d + L2-regularized Fast 14d knots) +
   Per-Series Semi-Monthly Payday Harmonics + Annual Harmonics + repair_panel_v19 + EQ + OOF tx + hol_lag2/3 + Huber-Hurdle + EMA.
3. SCHOOL_NeuralExtrap_V20: Dedicated 4Y PyTorch SCHOOL network with explicit linear promo-extrapolation skip +
   2017-vs-2016 BTS surge velocity (`m14 - ly14_o`) + FiLM Hurdle MLP + EMA.
4. SCHOOL_LinearTree_V20: Upgraded 5-seed Hurdle `linear_tree=True` LightGBM with 2017 BTS surge velocity & store-type interactions.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, LGBMRegressor
from torch import nn
from torch.nn import functional as F

from src.cpu_runtime import pin_worker_threads, recommend_cpu_plan
from src.neural_models import NeuralPanelData, _cumulative, _known_calendar, _mlp
from src.v19_core import SIERRA_AMAZONIA_STATES, forecast_future_transactions
from train_v14_seq_txoil import _load_oil_series
from train_v15_fast_breakthrough import _earthquake_mask


# =============================================================================
# 1. Neural_V20_DeepSeq2H (84-day Multi-Scale Dilated ResTCN d=1,2,4,7,14 + GRU + Horizon Attn)
# =============================================================================


class _DeepSeq2HDataV20:
    """84-day raw daily sequence tensor builder with EQ mask, Pastaza Sierra, OOF full_tx, hol_lag2/3, and seasonal sampling."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray, lookback: int = 84):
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

        promo_3d = np.log1p(np.clip(panel.promos[:T_all].reshape(T_all, self.nstore, self.nfam), 0.0, None)).astype(np.float32)
        fam_promo = promo_3d.mean(axis=1, keepdims=True)
        store_promo = promo_3d.mean(axis=2, keepdims=True)
        fam_mean = (log_3d.sum(axis=1) / np.maximum(1.0, valid_3d.sum(axis=1))).astype(np.float32)

        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.store_state = pd.Categorical(meta["state"]).codes.copy().astype(np.int64)
        self.store_kind = pd.Categorical(meta["type"]).codes.copy().astype(np.int64)
        self.store_cluster = pd.Categorical(meta["cluster"]).codes.copy().astype(np.int64)
        self.is_sierra = meta["state"].isin(SIERRA_AMAZONIA_STATES).to_numpy(dtype=np.float32)

        state_peer = np.zeros_like(log_3d)
        for st in sorted(set(self.store_state)):
            sub = self.store_state == st
            m = log_3d[:, sub].sum(axis=1, keepdims=True) / np.maximum(1.0, valid_3d[:, sub].sum(axis=1, keepdims=True))
            state_peer[:, sub] = m

        # OOF forecasted transactions covering BOTH past and future [0..T_all)!
        self.tx_norm = (full_tx[:T_all] / 8.0).astype(np.float32)
        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)
        cal, hol = _known_calendar(panel, data_dir)
        dates = pd.DatetimeIndex(panel.dates[:T_all])
        self.doy = dates.dayofyear.to_numpy(dtype=np.float32)
        self.dow_oh = np.eye(7, dtype=np.float32)[dates.dayofweek.to_numpy()]
        self.cal = cal[:T_all]
        self.hol = hol[:T_all]

        nat_hol = hol[:T_all, :, 0]
        self.hol_lag2 = np.zeros_like(nat_hol)
        self.hol_lag2[2:] = nat_hol[:-2]
        self.hol_lag3 = np.zeros_like(nat_hol)
        self.hol_lag3[3:] = nat_hol[:-3]

        self.log_2d = log_3d.reshape(self.cutoff, self.nseries)
        self.valid_2d = valid_3d.reshape(self.cutoff, self.nseries)
        self.promo_2d = promo_3d.reshape(T_all, self.nseries)
        self.fam_promo_2d = np.broadcast_to(fam_promo, promo_3d.shape).reshape(T_all, self.nseries)
        self.store_promo_2d = np.broadcast_to(store_promo, promo_3d.shape).reshape(T_all, self.nseries)
        self.fam_mean_2d = np.broadcast_to(fam_mean[:, None, :], log_3d.shape).reshape(self.cutoff, self.nseries)
        self.state_peer_2d = state_peer.reshape(self.cutoff, self.nseries)
        self.cum_log = _cumulative(self.log_2d, 1)
        self.cum_val = _cumulative(self.valid_2d.astype(np.float32), 1)
        self.ser_store = np.repeat(np.arange(self.nstore, dtype=np.int64), self.nfam)
        self.ser_fam = np.tile(np.arange(self.nfam, dtype=np.int64), self.nstore)

    def make_batch(self, origins: np.ndarray, series: np.ndarray, with_targets: bool = True):
        B = len(origins)
        L, H = self.L, self.h
        s_idx = self.ser_store[series]
        f_idx = self.ser_fam[series]

        t_past = origins[:, None] - L + np.arange(L)[None, :]
        ser_p = series[:, None]
        st_p = s_idx[:, None]

        y_p = self.log_2d[t_past, ser_p]
        v_p = self.valid_2d[t_past, ser_p].astype(np.float32)
        mu28 = (y_p[:, -28:] * v_p[:, -28:]).sum(axis=1, keepdims=True) / np.maximum(1.0, v_p[:, -28:].sum(axis=1, keepdims=True))
        p_p = self.promo_2d[t_past, ser_p]
        fp_p = self.fam_promo_2d[t_past, ser_p]
        sp_p = self.store_promo_2d[t_past, ser_p]
        fm_p = self.fam_mean_2d[t_past, ser_p]
        stp_p = self.state_peer_2d[t_past, ser_p]
        tx_p = self.tx_norm[t_past, st_p]
        tx28 = tx_p[:, -28:].mean(axis=1, keepdims=True)
        oil_p = self.oil_shock[t_past]
        dow_p = self.dow_oh[t_past]
        hol_p = self.hol[t_past, st_p]
        cal_p = self.cal[t_past, :6]

        x_past = np.concatenate(
            [
                np.stack(
                    [
                        y_p - mu28, y_p, v_p, (y_p > 0).astype(np.float32),
                        p_p, fp_p, sp_p, fm_p - mu28, stp_p - mu28,
                        tx_p, tx_p - tx28, oil_p,
                    ],
                    axis=-1,
                ),
                dow_p,
                hol_p,
                cal_p,
            ],
            axis=-1,
        ).astype(np.float32)

        t_fut = origins[:, None] + np.arange(H)[None, :]
        p_f = self.promo_2d[t_fut, ser_p]
        fp_f = self.fam_promo_2d[t_fut, ser_p]
        sp_f = self.store_promo_2d[t_fut, ser_p]
        p_mean28 = p_p[:, -28:].mean(axis=1, keepdims=True)
        tx_f = self.tx_norm[t_fut, st_p]
        oil_f = self.oil_shock[t_fut]
        oil_n_f = self.oil_norm[t_fut]
        dow_f = self.dow_oh[t_fut]
        hol_f = self.hol[t_fut, st_p]
        hl2_f = self.hol_lag2[t_fut, st_p]
        hl3_f = self.hol_lag3[t_fut, st_p]
        cal_f = self.cal[t_fut]

        # Exact YoY + Scale-invariant YoY Seasonal Delta!
        idx364 = np.maximum(0, t_fut - 364)
        y364 = np.where(self.valid_2d[idx364, ser_p], self.log_2d[idx364, ser_p] - mu28, 0.0)
        end364 = np.maximum(0, t_fut - 364 + 4)
        left364 = np.maximum(0, end364 - 7)
        c364 = self.cum_val[end364, ser_p] - self.cum_val[left364, ser_p]
        y364_7_raw = (self.cum_log[end364, ser_p] - self.cum_log[left364, ser_p]) / np.maximum(1.0, c364)
        y364_7 = np.where(c364 >= 2.0, y364_7_raw - mu28, 0.0)

        # Pure YoY seasonal delta vs origin-364 28d mean (cancels YoY level drift!)
        o364 = np.maximum(0, origins[:, None] - 364)
        o364_l = np.maximum(0, o364 - 28)
        co364 = self.cum_val[o364, ser_p] - self.cum_val[o364_l, ser_p]
        yo364_28 = (self.cum_log[o364, ser_p] - self.cum_log[o364_l, ser_p]) / np.maximum(1.0, co364)
        yoy_delta_364 = np.where((origins[:, None] >= 392) & (co364 >= 3.0) & (c364 >= 2.0), np.clip(y364_7_raw - yo364_28, -4.0, 4.0), 0.0)

        end728 = np.maximum(0, t_fut - 728 + 4)
        left728 = np.maximum(0, end728 - 7)
        c728 = self.cum_val[end728, ser_p] - self.cum_val[left728, ser_p]
        y728_7 = np.where(c728 >= 2.0, (self.cum_log[end728, ser_p] - self.cum_log[left728, ser_p]) / np.maximum(1.0, c728) - mu28, 0.0)

        h_pos = np.broadcast_to((np.arange(1, H + 1, dtype=np.float32) / H)[None, :], (B, H))
        sierra_f = np.broadcast_to(self.is_sierra[s_idx, None], (B, H))
        mu_f = np.broadcast_to(mu28, (B, H))

        x_fut = np.concatenate(
            [
                np.stack(
                    [
                        mu_f, p_f, p_f - p_mean28, fp_f, sp_f,
                        tx_f, tx_f - tx28, oil_f, oil_n_f,
                        y364, y364_7, yoy_delta_364, y728_7,
                        hl2_f, hl3_f, h_pos, sierra_f,
                    ],
                    axis=-1,
                ),
                dow_f,
                hol_f,
                cal_f,
            ],
            axis=-1,
        ).astype(np.float32)

        ids = np.column_stack((s_idx, f_idx, series, self.store_kind[s_idx], self.store_state[s_idx], self.store_cluster[s_idx])).astype(np.int64)
        if not with_targets:
            return torch.from_numpy(x_past), torch.from_numpy(x_fut), torch.from_numpy(ids), torch.from_numpy(mu28.astype(np.float32))
        y_f = self.log_2d[t_fut, ser_p].astype(np.float32)
        v_f = self.valid_2d[t_fut, ser_p].astype(np.float32)
        return (
            torch.from_numpy(x_past),
            torch.from_numpy(x_fut),
            torch.from_numpy(ids),
            torch.from_numpy(mu28.astype(np.float32)),
            torch.from_numpy(y_f),
            torch.from_numpy(v_f),
        )


class _DilatedResBlockV20(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(4, ch)
        self.norm2 = nn.GroupNorm(4, ch)
        self.drop = nn.Dropout(0.06)

    def forward(self, x):
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.drop(F.silu(self.norm2(self.conv2(h))))
        return x + h


class _DeepSeq2HorizonV20Net(nn.Module):
    """Multi-Scale Dilated ResTCN (d=1,2,4,7,14) + GRU + Multi-Lag Weekly/Biweekly Lookup + Cross-Horizon Attention."""

    def __init__(self, c_past: int, c_fut: int, nstore: int, nfam: int, nkind: int, nstate: int, ncluster: int, hidden: int = 72):
        super().__init__()
        self.store_emb = nn.Embedding(nstore, 12)
        self.fam_emb = nn.Embedding(nfam, 16)
        self.ser_emb = nn.Embedding(nstore * nfam, 8)
        self.kind_emb = nn.Embedding(nkind, 4)
        self.state_emb = nn.Embedding(nstate, 6)
        self.cluster_emb = nn.Embedding(ncluster, 6)
        emb_dim = 12 + 16 + 8 + 4 + 6 + 6

        self.past_in = nn.Linear(c_past + emb_dim, hidden)
        self.tcn1 = _DilatedResBlockV20(hidden, dilation=1)
        self.tcn2 = _DilatedResBlockV20(hidden, dilation=2)
        self.tcn4 = _DilatedResBlockV20(hidden, dilation=4)
        self.tcn7 = _DilatedResBlockV20(hidden, dilation=7)    # exact 1-week stride!
        self.tcn14 = _DilatedResBlockV20(hidden, dilation=14)  # exact biweekly payday stride!
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)

        # Decoder receives future covariates + static embeddings + ctx_last + ctx_mean + same-DOW (t-7 & t-14)
        self.fut_proj = nn.Sequential(
            nn.Linear(c_fut + emb_dim + hidden * 4, 144),
            nn.LayerNorm(144),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(144, hidden),
            nn.SiLU(),
        )
        # Cross-Horizon Self-Attention across all 16 future days jointly!
        self.h_norm = nn.LayerNorm(hidden)
        self.h_attn = nn.MultiheadAttention(hidden, num_heads=4, dropout=0.05, batch_first=True)
        self.h_ffn = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, 128), nn.SiLU(), nn.Dropout(0.05), nn.Linear(128, hidden)
        )
        self.head = nn.Linear(hidden, 2)

    def forward(self, x_past, x_fut, ids, mu28):
        B, L, _ = x_past.shape
        H = x_fut.shape[1]
        emb = torch.cat(
            [
                self.store_emb(ids[:, 0]),
                self.fam_emb(ids[:, 1]),
                self.ser_emb(ids[:, 2]),
                self.kind_emb(ids[:, 3]),
                self.state_emb(ids[:, 4]),
                self.cluster_emb(ids[:, 5]),
            ],
            dim=-1,
        )
        hp = self.past_in(torch.cat([x_past, emb[:, None, :].expand(-1, L, -1)], dim=-1))
        hc = hp.transpose(1, 2)
        hc = self.tcn14(self.tcn7(self.tcn4(self.tcn2(self.tcn1(hc))))).transpose(1, 2)
        hg, h_last = self.gru(hc)

        ctx_last = h_last[-1]
        ctx_mean = hg[:, -28:, :].mean(dim=1)
        idx_w1 = torch.tensor([(L - 7 + (h % 7)) for h in range(H)], device=x_past.device)
        idx_w2 = torch.tensor([(L - 14 + (h % 7)) for h in range(H)], device=x_past.device)
        ctx_w1 = hg[:, idx_w1, :]
        ctx_w2 = hg[:, idx_w2, :]

        dec_in = torch.cat(
            [
                x_fut,
                emb[:, None, :].expand(-1, H, -1),
                ctx_last[:, None, :].expand(-1, H, -1),
                ctx_mean[:, None, :].expand(-1, H, -1),
                ctx_w1,
                ctx_w2,
            ],
            dim=-1,
        )
        hf = self.fut_proj(dec_in)
        hfn = self.h_norm(hf)
        hf = hf + self.h_attn(hfn, hfn, hfn, need_weights=False)[0]
        hf = hf + self.h_ffn(hf)
        out = self.head(hf)
        occ_logit = out[:, :, 0]
        pos_val = F.softplus(mu28 + out[:, :, 1])
        return occ_logit, pos_val


def predict_v20_deep_seq2h(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 2011,
    steps: int = 3400,
    batch_size: int = 96,
    threads: int = 4,
) -> np.ndarray:
    """Train 84-day Deep Multi-Scale Seq2Horizon TCN+GRU+HorizonAttn with seasonal sampling & EMA."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    data = _DeepSeq2HDataV20(panel, data_dir, full_tx=full_tx, lookback=84)

    lo_all = max(data.L + 10, data.cutoff - 1150)
    hi_all = data.cutoff - data.h
    all_orig = np.arange(lo_all, hi_all + 1)
    target_doy = float(data.doy[min(data.cutoff + 7, len(data.doy) - 1)])
    doy_diff = np.minimum(np.abs(data.doy[all_orig + 7] - target_doy), 365.25 - np.abs(data.doy[all_orig + 7] - target_doy))
    rec_orig = all_orig[all_orig >= max(lo_all, data.cutoff - 260)]
    sea_orig = all_orig[(doy_diff <= 45.0) & (all_orig < data.cutoff - 120)]

    # Build a rich training pool of ~120k sequence windows for fast zero-overhead batching!
    n_pool = 120000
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

    # Probe shapes
    xp0, xf0, ids0, mu0, _, _ = data.make_batch(orig_pool[:2], ser_pool[:2], with_targets=True)
    net = _DeepSeq2HorizonV20Net(
        xp0.shape[-1],
        xf0.shape[-1],
        data.nstore,
        data.nfam,
        int(data.store_kind.max()) + 1,
        int(data.store_state.max()) + 1,
        int(data.store_cluster.max()) + 1,
        hidden=72,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        ix = rng.integers(0, n_pool, size=batch_size)
        xp, xf, ids, mu28, yf, vf = data.make_batch(orig_pool[ix], ser_pool[ix], with_targets=True)
        occ_logit, pos_val = net(xp, xf, ids, mu28)
        pred = torch.sigmoid(occ_logit) * pos_val
        inc = (yf > 0).float()

        fit_loss = ((pred - yf).square() * vf).sum() / vf.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(occ_logit, inc, reduction="none") * vf).sum() / vf.sum().clamp_min(1)
        pos_m = inc * vf
        sale_loss = ((pos_val - yf).square() * pos_m).sum() / pos_m.sum().clamp_min(1)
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
        for left in range(0, data.nseries, 128):
            sl = slice(left, left + 128)
            xp, xf, ids, mu28 = data.make_batch(all_o[sl], all_ser[sl], with_targets=False)
            occ, pos = net(xp, xf, ids, mu28)
            preds.append((torch.sigmoid(occ) * pos).clamp(0.0, 18.0))
    # Shape: (nseries, H) -> transpose to (H, nseries)
    pred_hs = torch.cat(preds, dim=0).numpy().T
    return np.expm1(pred_hs)


# =============================================================================
# 2. Neural_V20_DualSplineFactor (Slow 42d + Fast 14d Dual Spline + Per-Series Payday + Huber-Hurdle)
# =============================================================================


class _DualSplineFactorV20Net(nn.Module):
    """Dual-Scale Structural Spline-Factor (Slow 42d + L2-regularized Fast 14d knots) + Per-Series Annual & Payday Harmonics."""

    def __init__(self, data: dict):
        super().__init__()
        self.data = data
        pos_init = data["pos_init"]
        occ_init = data["occ_init"]
        n_fast = int(data["n_fast_knots"])
        _, nstore, nfamily = pos_init.shape
        self.nfamily = nfamily
        n_ann = data["annual"].shape[-1]

        # Slow spline (42d spacing) + Fast residual spline (14d spacing, initialized at 0 and regularized!)
        self.pos_level = nn.Parameter(pos_init.clone())
        self.occ_level = nn.Parameter(occ_init.clone())
        self.pos_fast = nn.Parameter(torch.zeros(n_fast, nstore, nfamily))
        self.occ_fast = nn.Parameter(torch.zeros(n_fast, nstore, nfamily))
        self.register_buffer("pos_init", pos_init.clone())
        self.register_buffer("occ_init", occ_init.clone())

        # Per-series Annual + Semi-Monthly Payday harmonics (10 dims!)
        self.annual_sf = nn.Parameter(torch.zeros(nstore, nfamily, n_ann))
        self.annual_fam = nn.Parameter(torch.zeros(nfamily, n_ann))
        self.trend_logit = nn.Parameter(torch.full((nfamily,), -2.0))

        self.week_pos = nn.Parameter(torch.zeros(nstore, 7, nfamily))
        self.week_occ = nn.Parameter(torch.zeros(nstore, 7, nfamily))
        self.week_store = nn.Parameter(torch.zeros(nstore, 7))
        self.store = nn.Embedding(nstore, 12)
        self.kind = nn.Embedding(int(data["kind"].max()) + 1, 5)
        self.cluster = nn.Embedding(int(data["cluster"].max()) + 1, 6)
        self.state = nn.Embedding(int(data["state"].max()) + 1, 6)
        self.weekday = nn.Embedding(7, 5)

        self.loading = nn.Parameter(torch.zeros(nstore, nfamily, 6))
        self.family_loading = nn.Parameter(torch.zeros(nfamily, 6))
        self.store_network = _mlp(12 + 5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily * 2, 80, 6)
        self.family_pos_net = _mlp(5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily, 88, nfamily)
        self.family_occ_net = _mlp(5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily, 64, nfamily)
        self.family = nn.Embedding(nfamily, 10)
        self.promo_net = _mlp(10 + 6 + 5 + 1 + 2, 48, 2)
        self.promo_slopes = nn.Parameter(torch.zeros(nstore, nfamily, 4))
        self.family_promo = nn.Parameter(torch.zeros(nfamily, 4))
        self.register_buffer("families", torch.arange(nfamily))

    def _interp(self, param: torch.Tensor, pos: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        idx = pos.long()
        frac = (pos - idx)[:, None]
        nxt = (idx + 1).clamp_max(len(param) - 1)
        return (1.0 - frac) * param[idx, s] + frac * param[nxt, s]

    def forward(self, t, s):
        d = self.data
        p_slow = self._interp(self.pos_level, d["position"][t], s)
        o_slow = self._interp(self.occ_level, d["position"][t], s)
        p_fast = self._interp(self.pos_fast, d["position_fast"][t], s)
        o_fast = self._interp(self.occ_fast, d["position_fast"][t], s)
        p_lvl = p_slow + p_fast
        o_lvl = o_slow + o_fast

        if len(self.pos_level) >= 2:
            slope = (self.pos_level[-1, s] - self.pos_level[-2, s]).clamp(-0.35, 0.35)
            damp = 0.32 * torch.sigmoid(self.trend_logit)[None, :]
            p_lvl = p_lvl + damp * slope * d["extrap"][t][:, None]

        ann = d["annual"][t]
        ann_coeff = self.annual_sf[s] + self.annual_fam[None, :, :]
        ann_term = (ann_coeff * ann[:, None, :]).sum(-1)

        p = d["promo"][t, s]
        cal = d["common"][t, s]
        dow = d["dow"][t]
        loc = torch.cat((self.kind(d["kind"][s]), self.state(d["state"][s]), self.cluster(d["cluster"][s]), self.weekday(dow), cal), -1)
        traffic = self.store_network(torch.cat((self.store(s), loc, p[:, :, 0], p[:, :, 0] - p[:, :, 2]), -1))
        load = self.loading[s] + self.family_loading
        traffic_term = traffic[:, 0, None] + (traffic[:, None, :] * load).sum(-1)

        fam_in = torch.cat((loc, p[:, :, 1]), -1)
        fam_pos = self.family_pos_net(fam_in)
        fam_occ = self.family_occ_net(fam_in)

        slopes = self.promo_slopes[s] + self.family_promo
        raw = p[:, :, 0]
        # Nonlinear promo basis: log1p(p), p>0, p - peer_p, sqrt(log1p(p))
        linear = (slopes * torch.stack((raw, (raw > 0).float(), raw - p[:, :, 2], torch.sqrt(raw.clamp_min(0.0) + 1e-4)), -1)).sum(-1)
        dow_vec = self.weekday(dow)[:, None, :].expand(-1, self.nfamily, -1)
        pfeat = torch.cat(
            (p, self.family(self.families).expand(len(t), -1, -1), dow_vec, p_lvl[:, :, None], (raw - p[:, :, 4])[:, :, None], (raw - p[:, :, 5])[:, :, None]),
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
        dpf = self.pos_fast[1:] - self.pos_fast[:-1]
        dof = self.occ_fast[1:] - self.occ_fast[:-1]
        return (
            0.045 * (dp.square() + 0.0025).sqrt().mean()
            + 0.030 * (do.square() + 0.0025).sqrt().mean()
            + 0.080 * dpf.square().mean()
            + 0.060 * dof.square().mean()
            + 0.035 * self.pos_fast.square().mean()
            + 0.025 * self.occ_fast.square().mean()
            + 0.009 * (self.pos_level - self.pos_init).square().mean()
            + 0.008 * (self.occ_level - self.occ_init).square().mean()
            + 0.075 * self.week_pos.square().mean()
            + 0.050 * self.week_occ.square().mean()
            + 0.065 * self.promo_slopes.square().mean()
            + 0.055 * self.loading.square().mean()
            + 0.045 * self.annual_sf.square().mean()
            + 0.012 * self.annual_fam.square().mean()
        )


def predict_v20_dual_spline_factor(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 2021,
    span: int = 1460,
    spacing_slow: int = 42,
    spacing_fast: int = 14,
    steps: int = 3300,
    threads: int = 4,
) -> np.ndarray:
    """Dual-Scale Structural Spline-Factor (Slow 42d + Fast 14d) + Per-Series Payday Harmonics + Huber-Hurdle + EMA."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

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
    is_sierra = info.state.isin(SIERRA_AMAZONIA_STATES).to_numpy(dtype=np.float32)

    calendar, holidays = _known_calendar(panel, data_dir)
    oil_norm, oil_shock = _load_oil_series(panel, data_dir)
    tx_sub = full_tx[start:end]
    tx_mean_s = np.where((tx_sub[: len(logs)] > 0.5).sum(axis=0) > 0, tx_sub[: len(logs)].mean(axis=0), 6.0)
    tx_rel = np.clip(tx_sub - tx_mean_s[None, :], -1.5, 1.5).astype("float32")

    nat_hol = holidays[:, :, 0]
    hol_lag2 = np.zeros_like(nat_hol)
    hol_lag2[2:] = nat_hol[:-2]
    hol_lag3 = np.zeros_like(nat_hol)
    hol_lag3[3:] = nat_hol[:-3]

    dates = pd.DatetimeIndex(panel.dates[start:end])
    theta = 2.0 * np.pi * dates.dayofyear.to_numpy() / 365.25
    day = dates.day.to_numpy()
    month_length = dates.days_in_month.to_numpy()
    semi_phase = np.where(day < 16, (day - 1) / 15.0, (day - 16) / np.maximum(month_length - 15.0, 1.0))
    doy = dates.dayofyear.to_numpy().astype(np.float32)
    bts_bell = np.exp(-0.5 * ((doy - 232.0) / 18.0) ** 2).astype(np.float32)
    bts_early = np.exp(-0.5 * ((doy - 210.0) / 12.0) ** 2).astype(np.float32)

    # 10-dim per-series annual + semi-monthly payday basis!
    annual_basis = np.column_stack(
        [
            np.sin(theta), np.cos(theta), np.sin(2.0 * theta), np.cos(2.0 * theta),
            bts_bell, bts_early,
            np.sin(2.0 * np.pi * semi_phase), np.cos(2.0 * np.pi * semi_phase),
            np.sin(4.0 * np.pi * semi_phase), np.cos(4.0 * np.pi * semi_phase),
        ]
    ).astype("float32")

    cal_mat = np.column_stack(
        [
            calendar[start:end],
            *[f(k * theta) for k in (3, 4, 6, 9, 12) for f in (np.cos, np.sin)],
            *[f(k * 2.0 * np.pi * semi_phase) for k in (1, 2, 3) for f in (np.cos, np.sin)],
            oil_norm[start:end], oil_shock[start:end], bts_bell, bts_early,
        ]
    ).astype("float32")
    h = holidays[start:end]
    sierra_tx = np.stack(
        [
            np.outer(bts_bell, is_sierra),
            np.outer(bts_early, is_sierra),
            np.broadcast_to(is_sierra[None, :], (len(dates), nstore)),
            tx_rel,
            tx_sub / 8.0,
            hol_lag2[start:end],
            hol_lag3[start:end],
        ],
        axis=-1,
    ).astype("float32")
    common = np.concatenate((np.broadcast_to(cal_mat[:, None], (len(dates), nstore, cal_mat.shape[-1])), h, sierra_tx), axis=-1)

    promo = np.log1p(np.clip(panel.promos[start:end].reshape(-1, nstore, nfamily), 0.0, None))
    same = np.empty_like(promo)
    for group in np.unique(kind):
        idx = kind == group
        same[:, idx] = promo[:, idx].mean(axis=1, keepdims=True)
    prep = np.stack(
        (promo, np.broadcast_to(promo.mean(axis=1, keepdims=True), promo.shape), same, np.broadcast_to(promo.mean(axis=2, keepdims=True), promo.shape)),
        axis=-1,
    )
    for age in (7, 28):
        hist_p = np.concatenate([promo[:1].repeat(age, 0), promo]).cumsum(axis=0, dtype="float64")
        trailing = ((hist_p[age:] - hist_p[:-age]) / age).astype("float32")
        prep = np.concatenate((prep, trailing[:, :, :, None]), axis=-1)

    train_days = len(logs)
    knots_slow = np.arange(train_days - 1 - spacing_slow // 2, -1, -spacing_slow)[::-1].copy()
    pos_slow = np.interp(np.arange(len(dates)), knots_slow, np.arange(len(knots_slow)))
    extrap_frac = np.maximum(0.0, (np.arange(len(dates)) - knots_slow[-1]) / float(spacing_slow)).astype("float32")

    knots_fast = np.arange(train_days - 1 - spacing_fast // 2, -1, -spacing_fast)[::-1].copy()
    pos_fast = np.interp(np.arange(len(dates)), knots_fast, np.arange(len(knots_fast)))

    pos_init, occ_init = [], []
    days_idx = np.arange(train_days)
    pos_mask = (logs > 0) & keep
    for k in knots_slow:
        span_k = np.exp(-np.abs(days_idx - k) / max(24.0, spacing_slow * 1.5))[:, None, None]
        w_all, w_pos = span_k * keep, span_k * pos_mask
        occ_rate = np.clip((w_pos.sum(0) + 0.3) / (w_all.sum(0) + 0.6), 0.02, 0.98)
        occ_init.append(np.log(occ_rate / (1.0 - occ_rate)))
        pos_init.append((logs * w_pos).sum(0) / np.maximum(w_pos.sum(0), 1e-4))

    t, s = np.where(keep.any(axis=2))
    recency = np.exp(-0.0024 * (train_days - 1 - t))
    weight = recency / recency.sum()

    def _t(a):
        return torch.as_tensor(np.ascontiguousarray(a).copy())

    data = dict(
        logs=_t(logs),
        valid=_t(keep.astype("float32")),
        promo=_t(prep.astype("float32")),
        common=_t(common.astype("float32")),
        annual=_t(annual_basis),
        dow=_t(dates.dayofweek.to_numpy(dtype="int64")),
        position=_t(pos_slow.astype("float32")),
        position_fast=_t(pos_fast.astype("float32")),
        n_fast_knots=len(knots_fast),
        extrap=_t(extrap_frac),
        kind=_t(kind.astype("int64")),
        state=_t(state.astype("int64")),
        cluster=_t(cluster.astype("int64")),
        pos_init=_t(np.stack(pos_init).astype("float32")),
        occ_init=_t(np.stack(occ_init).astype("float32")),
    )
    mod = _DualSplineFactorV20Net(data)
    specific = (
        mod.pos_level, mod.occ_level, mod.pos_fast, mod.occ_fast, mod.annual_sf, mod.annual_fam,
        mod.trend_logit, mod.week_pos, mod.week_occ, mod.week_store, mod.loading, mod.promo_slopes,
        mod.family_loading, mod.family_promo,
    )
    ids_set = set(map(id, specific))
    optim = torch.optim.AdamW(
        [
            {"params": list(specific), "lr": 0.021, "weight_decay": 0.0002},
            {"params": [p for p in mod.parameters() if id(p) not in ids_set], "lr": 0.0018, "weight_decay": 0.007},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=steps, eta_min=0.0002)

    ema_start = int(steps * 0.78)
    ema_state = None
    for step, inds in enumerate(rng.choice(len(t), size=(steps, 128), p=weight)):
        tday = torch.as_tensor(t[inds])
        store = torch.as_tensor(s[inds])
        occ_logit, pos = mod(tday, store)
        yy = data["logs"][tday, store]
        vv = data["valid"][tday, store]
        inc = (yy > 0).float()
        pred = torch.sigmoid(occ_logit) * pos
        # Huber-stabilized Hurdle loss (proved strongest on 4Y Spline-Factor in v18!)
        err = 0.85 * (pred - yy).square() + 0.15 * F.smooth_l1_loss(pred, yy, reduction="none", beta=0.6)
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
    t_fut = np.repeat(np.arange(train_days, train_days + panel.horizon), nstore)
    s_fut = np.tile(np.arange(nstore), panel.horizon)
    preds = []
    with torch.inference_mode():
        for j in range(0, len(t_fut), 128):
            occ, pos = mod(torch.as_tensor(t_fut[j : j + 128]), torch.as_tensor(s_fut[j : j + 128]))
            preds.append(torch.sigmoid(occ) * pos)
    return np.expm1(torch.cat(preds).clamp(0.0, 18.0).numpy()).reshape(panel.horizon, -1)


# =============================================================================
# 3 & 4. Dedicated 4Y SCHOOL Extrapolation Specialists (NeuralExtrap_V20 + LinearTree_V20)
# =============================================================================


def _build_school_v20_matrices(panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray):
    """Build 100%-causal 4Y SCHOOL feature matrix including 2017-vs-2016 BTS surge velocity (`m14 - ly14_o`)!"""
    fam_idx = list(panel.families).index("SCHOOL AND OFFICE SUPPLIES")
    S, T, H = panel.n_stores, panel.cutoff, panel.horizon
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

    cal, hol = _known_calendar(panel, data_dir)
    oil_norm, oil_shock = _load_oil_series(panel, data_dir)

    doy = dates.dayofyear.to_numpy(dtype=np.float32)
    dow = dates.dayofweek.to_numpy(dtype=np.float32)
    dom = dates.day.to_numpy(dtype=np.float32)
    year = dates.year.to_numpy(dtype=np.float32) - 2015.0
    bts_sierra = np.exp(-0.5 * ((doy - 234.0) / 18.0) ** 2).astype(np.float32)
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

    m_p1, m_p3 = (p_cnt[:T] >= 1) & valid, (p_cnt[:T] >= 3) & valid
    cy_p1, cv_p1 = _cum(y_log * m_p1), _cum(m_p1.astype(np.float32))
    cy_p3, cv_p3 = _cum(y_log * m_p3), _cum(m_p3.astype(np.float32))

    n_st, n_tp = int(st_state.max()) + 1, int(st_type.max()) + 1
    st_cy, st_cv = np.zeros((n_st, T + 1)), np.zeros((n_st, T + 1))
    for k in range(n_st):
        sub = st_state == k
        st_cy[k], st_cv[k] = _cum(y_log[:, sub].sum(axis=1)), _cum(valid[:, sub].sum(axis=1).astype(np.float32))
    tp_cy, tp_cv = np.zeros((n_tp, T + 1)), np.zeros((n_tp, T + 1))
    for k in range(n_tp):
        sub = st_type == k
        tp_cy[k], tp_cv[k] = _cum(y_log[:, sub].sum(axis=1)), _cum(valid[:, sub].sum(axis=1).astype(np.float32))

    p_chain_mean = p_log.mean(axis=1)
    p_sierra_mean = p_log[:, is_sierra > 0.5].mean(axis=1)
    p_coast_mean = p_log[:, is_sierra < 0.5].mean(axis=1)
    p_cnt_roll7 = pd.DataFrame(p_log).rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
    p_cnt_roll28 = pd.DataFrame(p_log).rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)

    run0 = np.zeros((T + 1, S), dtype=np.float32)
    cur = np.full(S, 180.0, dtype=np.float32)
    run0[0] = cur
    for d in range(T):
        cur = np.where((y_log[d] > 0) & valid[d], 0.0, np.minimum(cur + 1.0, 365.0))
        run0[d + 1] = cur
    run0_log = np.log1p(run0)

    def _rmean(c_arr, n_arr, e_idx, w, s_idx):
        e = np.maximum(0, e_idx)
        l = np.maximum(0, e - w)
        cnt = n_arr[e, s_idx] - n_arr[l, s_idx]
        return (c_arr[e, s_idx] - c_arr[l, s_idx]) / np.maximum(1.0, cnt), cnt

    def _featurize(orig_d: np.ndarray, targ_d: np.ndarray, s_idx: np.ndarray):
        h_val = (targ_d - orig_d + 1).astype(np.float32)
        m7, _ = _rmean(cy, cv, orig_d, 7, s_idx)
        m14, _ = _rmean(cy, cv, orig_d, 14, s_idx)
        m28, _ = _rmean(cy, cv, orig_d, 28, s_idx)
        m91, _ = _rmean(cy, cv, orig_d, 91, s_idx)
        m365, _ = _rmean(cy, cv, orig_d, 365, s_idx)
        occ28, _ = _rmean(cpos, cv, orig_d, 28, s_idx)
        occ91, _ = _rmean(cpos, cv, orig_d, 91, s_idx)

        ly7, cly7 = _rmean(cy, cv, targ_d - 364 + 4, 7, s_idx)
        ly15, cly15 = _rmean(cy, cv, targ_d - 364 + 8, 15, s_idx)
        ly14_o, cly14_o = _rmean(cy, cv, orig_d - 364, 14, s_idx)
        ly28_o, cly28_o = _rmean(cy, cv, orig_d - 364, 28, s_idx)
        ly2_15, _ = _rmean(cy, cv, targ_d - 728 + 8, 15, s_idx)
        ly1_pt = np.where((targ_d >= 364) & valid[np.maximum(0, targ_d - 364), s_idx], y_log[np.maximum(0, targ_d - 364), s_idx], ly15)
        yoy_delta_15 = np.where((orig_d >= 392) & (cly28_o >= 3) & (cly15 >= 2), ly15 - ly28_o, 0.0)
        yoy_delta_7 = np.where((orig_d >= 392) & (cly28_o >= 3) & (cly7 >= 2), ly7 - ly28_o, 0.0)
        # V20 BTS surge velocity: how much hotter is current 14d vs exact same 14d last year!
        bts_surge_14 = np.where((orig_d >= 392) & (cly14_o >= 3), np.clip(m14 - ly14_o, -3.0, 4.0), 0.0)
        yoy_proj = np.where((orig_d >= 392) & (cly14_o >= 3) & (cly15 >= 2), ly15 + 0.65 * bts_surge_14, m14)

        stc, tpc = st_state[s_idx], st_type[s_idx]
        e364, l364 = np.maximum(0, targ_d - 364 + 8), np.maximum(0, np.maximum(0, targ_d - 364 + 8) - 15)
        st_ly = (st_cy[stc, e364] - st_cy[stc, l364]) / np.maximum(1.0, st_cv[stc, e364] - st_cv[stc, l364])
        tp_ly = (tp_cy[tpc, e364] - tp_cy[tpc, l364]) / np.maximum(1.0, tp_cv[tpc, e364] - tp_cv[tpc, l364])
        st_cur = (st_cy[stc, orig_d] - st_cy[stc, np.maximum(0, orig_d - 14)]) / np.maximum(1.0, st_cv[stc, orig_d] - st_cv[stc, np.maximum(0, orig_d - 14)])

        lo730 = np.maximum(0, orig_d - 730)
        cnt730 = np.maximum(1.0, cv[orig_d, s_idx] - cv[lo730, s_idx])
        my730 = (cy[orig_d, s_idx] - cy[lo730, s_idx]) / cnt730
        mp730 = (cp[orig_d, s_idx] - cp[lo730, s_idx]) / cnt730
        mp2_730 = (cp2[orig_d, s_idx] - cp2[lo730, s_idx]) / cnt730
        mpy730 = (cpy[orig_d, s_idx] - cpy[lo730, s_idx]) / cnt730
        slope730 = np.clip((mpy730 - mp730 * my730) / (np.maximum(0.0, mp2_730 - mp730**2) + 0.06), 0.0, 2.5)

        cnt_p1 = cv_p1[orig_d, s_idx] - cv_p1[lo730, s_idx]
        mu_p1 = (cy_p1[orig_d, s_idx] - cy_p1[lo730, s_idx] + 2.0 * my730) / (cnt_p1 + 2.0)
        cnt_p3 = cv_p3[orig_d, s_idx] - cv_p3[lo730, s_idx]
        mu_p3 = (cy_p3[orig_d, s_idx] - cy_p3[lo730, s_idx] + 2.0 * mu_p1) / (cnt_p3 + 2.0)

        p_now = p_log[targ_d, s_idx]
        p_raw = p_cnt[targ_d, s_idx]
        p_o7 = p_cnt_roll7[np.maximum(0, orig_d - 1), s_idx]
        p_o28 = p_cnt_roll28[np.maximum(0, orig_d - 1), s_idx]
        p_t7 = p_cnt_roll7[targ_d, s_idx]
        p_t28 = p_cnt_roll28[targ_d, s_idx]
        p_prev1 = p_log[np.maximum(0, targ_d - 1), s_idx]
        p_next1 = p_log[np.minimum(end - 1, targ_d + 1), s_idx]
        lin_extrap = m28 + slope730 * (p_now - p_o28)
        lin_extrap_zero = my730 + slope730 * (p_now - mp730)

        sier = is_sierra[s_idx]
        is_typeA = (st_type[s_idx] == 0).astype(np.float32)
        tx_t = full_tx[targ_d, s_idx]

        # Note: first 5 columns are exact linear-extrapolation skip inputs for NeuralExtrap_V20!
        X = np.column_stack([
            p_now, p_now * sier, p_now * is_typeA * sier, lin_extrap, yoy_proj,
            p_raw, np.sqrt(p_raw), p_t7, p_t28, p_now - p_o7, p_now - p_o28,
            p_prev1, p_next1, p_chain_mean[targ_d], p_sierra_mean[targ_d], p_coast_mean[targ_d],
            p_now * is_typeA, p_now * bts_sierra[targ_d] * sier,
            slope730, lin_extrap_zero, mu_p1, mu_p3, bts_surge_14,
            m7, m14, m28, m91, m365, m7 - m28, m14 - m28, occ28, occ91, run0_log[orig_d, s_idx],
            ly7, ly15, ly2_15, ly1_pt, yoy_delta_15, yoy_delta_7,
            st_ly, tp_ly, st_cur,
            h_val, doy[targ_d], dow[targ_d], dom[targ_d], year[targ_d],
            bts_sierra[targ_d], bts_coast[targ_d], bts_sierra[targ_d] * sier, bts_coast[targ_d] * (1.0 - sier),
            sier, is_typeA, tx_t, oil_norm[targ_d], oil_shock[targ_d],
            s_idx.astype(np.float32), st_type[s_idx].astype(np.float32),
            st_state[s_idx].astype(np.float32), st_cluster[s_idx].astype(np.float32),
        ]).astype(np.float32)
        X = np.hstack([X, cal[targ_d], hol[targ_d, s_idx]]).astype(np.float32)
        return X, s_idx, st_type[s_idx], st_state[s_idx], dow[targ_d].astype(np.int64)

    rng = np.random.default_rng(2099)
    days_all = np.arange(max(370, T - 1350), T)
    t1 = np.repeat(days_all, S)
    s1 = np.tile(np.arange(S), len(days_all))
    o1 = t1 - rng.integers(0, H, size=len(t1))
    is_hi = (t1 >= T - 180) | ((dates[t1].month >= 7) & (dates[t1].month <= 9))
    t2, s2 = t1[is_hi], s1[is_hi]
    o2 = t2 - rng.integers(0, H, size=len(t2))

    t_tr, s_tr, o_tr = np.concatenate([t1, t2]), np.concatenate([s1, s2]), np.concatenate([o1, o2])
    ok = valid[t_tr, s_tr]
    t_tr, s_tr, o_tr = t_tr[ok], s_tr[ok], o_tr[ok]
    X_tr, s_id_tr, tp_tr, st_tr, dow_tr = _featurize(o_tr, t_tr, s_tr)
    y_tr = y_log[t_tr, s_tr].astype(np.float32)
    age = (T - t_tr).astype(np.float32)
    sw = np.where(age <= 180, 1.4, np.where(age <= 400, 1.15, 0.85)).astype(np.float32)

    t_te = np.repeat(np.arange(T, end), S)
    s_te = np.tile(np.arange(S), H)
    o_te = np.full_like(t_te, T)
    X_te, s_id_te, tp_te, st_te, dow_te = _featurize(o_te, t_te, s_te)
    return (X_tr, y_tr, sw, s_id_tr, tp_tr, st_tr, dow_tr), (X_te, s_id_te, tp_te, st_te, dow_te)


class _SchoolNeuralExtrapNetV20(nn.Module):
    """Dedicated 4Y SCHOOL Hurdle Network with explicit per-store linear promo extrapolation skip."""

    def __init__(self, nfeat: int, nstore: int, ntype: int, nstate: int):
        super().__init__()
        self.store_emb = nn.Embedding(nstore, 12)
        self.type_emb = nn.Embedding(ntype, 4)
        self.state_emb = nn.Embedding(nstate, 6)
        self.dow_emb = nn.Embedding(7, 4)
        # Explicit per-store linear extrapolation weights on [p_now, p_now*sier, p_now*typeA*sier, lin_extrap, yoy_proj]
        self.store_lin = nn.Embedding(nstore, 5)
        nn.init.zeros_(self.store_lin.weight)
        self.global_lin = nn.Linear(5, 1)
        nn.init.zeros_(self.global_lin.weight)
        nn.init.zeros_(self.global_lin.bias)

        self.net = nn.Sequential(
            nn.Linear(nfeat + 26, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.head = nn.Linear(64, 2)

    def forward(self, x_norm, x_raw5, s_id, tp_id, st_id, dow_id):
        emb = torch.cat([self.store_emb(s_id), self.type_emb(tp_id), self.state_emb(st_id), self.dow_emb(dow_id)], dim=-1)
        h = self.net(torch.cat([x_norm, emb], dim=-1))
        out = self.head(h)
        # Smooth linear promo extrapolation skip (unbounded linearly above 2016 promo!)
        lin_skip = self.global_lin(x_raw5).squeeze(-1) + (self.store_lin(s_id) * x_raw5).sum(dim=-1)
        occ_logit = out[:, 0]
        pos = F.softplus(out[:, 1] + lin_skip)
        return occ_logit, pos


def _train_school_neural_extrap_seed(payload: tuple) -> np.ndarray:
    """Top-level picklable worker training 1 seed of _SchoolNeuralExtrapNetV20 at 1 pinned CPU thread."""
    seed, steps, Xn_tr_np, Xn_te_np, Xr5_tr_np, Xr5_te_np, y_np, sw_np, ids_tr, ids_te, dims = payload
    pin_worker_threads(1)
    torch.manual_seed(seed)

    Xn_tr, Xn_te = torch.from_numpy(Xn_tr_np), torch.from_numpy(Xn_te_np)
    Xr5_tr, Xr5_te = torch.from_numpy(Xr5_tr_np), torch.from_numpy(Xr5_te_np)
    y_t, sw_t = torch.from_numpy(y_np), torch.from_numpy(sw_np)
    s_tr_t, tp_tr_t, st_tr_t, dow_tr_t = map(torch.from_numpy, ids_tr)
    s_te_t, tp_te_t, st_te_t, dow_te_t = map(torch.from_numpy, ids_te)
    nfeat, nstore, ntype, nstate = dims
    n_rows = len(Xn_tr)

    net = _SchoolNeuralExtrapNetV20(nfeat, nstore, ntype, nstate)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0022, weight_decay=0.008)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)
    ema_start = int(steps * 0.78)
    ema_state = None
    for step in range(steps):
        ix = torch.randint(n_rows, (256,))
        occ, pos = net(Xn_tr[ix], Xr5_tr[ix], s_tr_t[ix], tp_tr_t[ix], st_tr_t[ix], dow_tr_t[ix])
        yy, ww = y_t[ix], sw_t[ix]
        inc = (yy > 0).float()
        pred = torch.sigmoid(occ) * pos
        fit_l = ((pred - yy).square() * ww).sum() / ww.sum()
        occ_l = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * ww).sum() / ww.sum()
        pos_w = inc * ww
        pos_l = ((pos - yy).square() * pos_w).sum() / pos_w.sum().clamp_min(1.0)
        loss = fit_l + 0.20 * occ_l + 0.14 * pos_l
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
                            ema_state[k].mul_(0.985).add_(v.detach(), alpha=0.015)
    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    with torch.inference_mode():
        occ, pos = net(Xn_te, Xr5_te, s_te_t, tp_te_t, st_te_t, dow_te_t)
        return (torch.sigmoid(occ) * pos).clamp(0.0, 12.0).numpy()


def prepare_school_neural_extrap_tensors(panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray) -> tuple:
    """Pre-compute normalized numpy tensors for SCHOOL_NeuralExtrap_V20 (shared across parallel seed workers)."""
    (X_tr, y_tr, sw, s_tr, tp_tr, st_tr, dow_tr), (X_te, s_te, tp_te, st_te, dow_te) = _build_school_v20_matrices(
        panel, data_dir, full_tx
    )
    mu = X_tr.mean(axis=0, keepdims=True)
    sd_x = X_tr.std(axis=0, keepdims=True) + 1e-5
    Xn_tr = ((X_tr - mu) / sd_x).astype(np.float32)
    Xn_te = ((X_te - mu) / sd_x).astype(np.float32)
    Xr5_tr = X_tr[:, :5].astype(np.float32, copy=True)
    Xr5_te = X_te[:, :5].astype(np.float32, copy=True)
    ids_tr = (s_tr.astype(np.int64), tp_tr.astype(np.int64), st_tr.astype(np.int64), dow_tr.astype(np.int64))
    ids_te = (s_te.astype(np.int64), tp_te.astype(np.int64), st_te.astype(np.int64), dow_te.astype(np.int64))
    dims = (X_tr.shape[1], panel.n_stores, int(tp_tr.max()) + 1, int(st_tr.max()) + 1)
    return Xn_tr, Xn_te, Xr5_tr, Xr5_te, y_tr, sw, ids_tr, ids_te, dims


def predict_school_neural_extrap_v20(
    panel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    full_tx: np.ndarray,
    seeds: tuple[int, ...] = (2051, 2052, 2053, 2054, 2055),
    threads: int = 1,
    workers: int | None = None,
) -> np.ndarray:
    """100%-CPU parallel multi-seed 4Y SCHOOL PyTorch network with explicit linear promo-extrapolation skip + EMA."""
    tensors = prepare_school_neural_extrap_tensors(panel, data_dir, full_tx)
    steps = 1400
    payloads = [(sd, steps, *tensors) for sd in seeds]
    plan = recommend_cpu_plan()
    max_w = min(len(seeds), workers if workers is not None else plan.neural_small[0])
    if max_w <= 1:
        preds_seeds = [_train_school_neural_extrap_seed(p) for p in payloads]
    else:
        with ProcessPoolExecutor(max_workers=max_w, initializer=pin_worker_threads, initargs=(1,)) as ex:
            preds_seeds = list(ex.map(_train_school_neural_extrap_seed, payloads))

    p_grid = np.mean(preds_seeds, axis=0).reshape(panel.horizon, panel.n_stores)
    m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
    fu_sch = fu_df.loc[m_sch, ["date", "store_nbr"]]
    d_map = {pd.Timestamp(d): idx for idx, d in enumerate(panel.dates[panel.cutoff : panel.cutoff + panel.horizon])}
    s_map = {int(s): idx for idx, s in enumerate(panel.stores)}
    arr_full = np.zeros(len(fu_df), dtype=np.float64)
    arr_full[m_sch] = np.clip(p_grid[fu_sch["date"].map(d_map).to_numpy(), fu_sch["store_nbr"].map(s_map).to_numpy()], 0.0, 12.0) * p_open[m_sch]
    return arr_full


def predict_school_lineartree_v20(
    panel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    full_tx: np.ndarray,
    seeds: tuple[int, ...] = (2091, 2092, 2093, 2094, 2095),
    n_jobs: int = 8,
) -> np.ndarray:
    """Upgraded 5-seed SCHOOL Hurdle LinearTree V20 with 2017 BTS surge velocity & store-type interactions."""
    (X_tr, y_tr, sw, *_), (X_te, *_) = _build_school_v20_matrices(panel, data_dir, full_tx)
    lgb_jobs = min(int(n_jobs), 8)
    pos_m = y_tr > 0
    preds_lin = []
    for sd in seeds:
        m_dir = LGBMRegressor(
            n_estimators=360, learning_rate=0.035, num_leaves=15, min_child_samples=50,
            linear_tree=True, linear_lambda=1.5,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.72, reg_lambda=9.0,
            n_jobs=lgb_jobs, verbose=-1, random_state=sd,
        )
        m_dir.fit(X_tr, y_tr, sample_weight=sw)
        p_d = np.clip(m_dir.predict(X_te), 0.0, 12.0)

        m_clf = LGBMClassifier(
            n_estimators=260, learning_rate=0.045, num_leaves=23, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.72, reg_lambda=6.0,
            n_jobs=lgb_jobs, verbose=-1, random_state=sd + 10,
        )
        m_clf.fit(X_tr, pos_m.astype(np.int32), sample_weight=sw)
        p_occ = m_clf.predict_proba(X_te)[:, 1]

        m_pos = LGBMRegressor(
            n_estimators=340, learning_rate=0.035, num_leaves=15, min_child_samples=45,
            linear_tree=True, linear_lambda=1.5,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.72, reg_lambda=9.0,
            n_jobs=lgb_jobs, verbose=-1, random_state=sd + 20,
        )
        m_pos.fit(X_tr[pos_m], y_tr[pos_m], sample_weight=sw[pos_m])
        p_h = p_occ * np.clip(m_pos.predict(X_te), 0.0, 12.0)
        preds_lin.append(0.55 * p_d + 0.45 * p_h)

    p_grid = np.mean(preds_lin, axis=0).reshape(panel.horizon, panel.n_stores)
    m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
    fu_sch = fu_df.loc[m_sch, ["date", "store_nbr"]]
    d_map = {pd.Timestamp(d): idx for idx, d in enumerate(panel.dates[panel.cutoff : panel.cutoff + panel.horizon])}
    s_map = {int(s): idx for idx, s in enumerate(panel.stores)}
    arr_full = np.zeros(len(fu_df), dtype=np.float64)
    arr_full[m_sch] = np.clip(p_grid[fu_sch["date"].map(d_map).to_numpy(), fu_sch["store_nbr"].map(s_map).to_numpy()], 0.0, 12.0) * p_open[m_sch]
    return arr_full

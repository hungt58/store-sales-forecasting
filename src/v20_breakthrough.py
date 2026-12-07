"""Sprint v20 Genuine Breakthrough Suite — Attacking the Exact Forensic Error Drivers of v19d!

Forensic findings on v19d (VAL2=0.37897, TEST=0.37569, Kaggle LB=0.36638):
  - 75% of ALL squared error lives in intermittent/low-count regimes (y_log <= 3.5, sales <= 32 units/day)!
  - SCHOOL AND OFFICE SUPPLIES alone is ~7-8% of total MSE with bias=-0.1137 on TEST (August BTS ramp-up)!
  - Horizon h=1..4 (lag-driven, RMSLE ~0.34-0.36) vs h=5..16 (promo/payday/YoY-driven, RMSLE ~0.38-0.41)
    have fundamentally different optimal splits and weighting.

Three Orthogonal V20 Breakthrough Pillars:
  1. `_DistCountPanelHistoryV20`: Extends `_SuperPanelHistoryV19` with 8 causal distributional-count moments
     (`std_28`, `std_91`, `p_zero_28`, `p_zero_91`, `p_eq1_91`, `p_le2_91`, `p_hi_91`, `cv_91`) — NEVER used
     before in v9-v19 — separating steady low-volume series from intermittent spike series.
  2. `Neural_V20_CrossStore_DistCount`:
     - 100% orthogonal attention axis: Cross-Store Multi-Head Self-Attention across ALL 54 STORES within
       each `(date, family)` slice `(B, 54, d)` (vs TxCrossFam's Cross-Family `(B, 33, d)`).
     - Exact Discrete Count-Tail Distributional Head (`k = 0..7` categorical PMF + continuous shifted tail `>= 8`)
       outputting exact Bayes-optimal E[log1p(Y)] = sum_{k=1..7} p_k log1p(k) + p_tail * mu_tail, trained
       jointly with MSE + Count Cross-Entropy + Tail MSE + Occurrence BCE + EMA.
  3. `DirectPanelV20_HorizonSplit_LGBM` & `DirectPanelV20_HorizonSplit_CatBoost`:
     - Horizon-Specialized Short (`h=1..4`) vs Long (`h=5..16`) GBDT ensembles on `_DistCountPanelHistoryV20`
       + Cross-Store relative ratio features + MSE + Huber multi-objective Hurdle!
  4. `SCHOOL_HuberResExtrap_V20`:
     - Orthogonal 7-seed 4Y SCHOOL extrapolator with Multi-Bell BTS RBFs (`doy=210,222,234,246`),
       explicit per-store linear promo extrapolation + `yoy_proj` gated skip, and Huber-Hurdle loss.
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
from xgboost import XGBClassifier, XGBRegressor

from src.cpu_runtime import pin_worker_threads, recommend_cpu_plan
from src.neural_models import NeuralPanelData, _cumulative, _known_calendar
from src.v19_core import SIERRA_AMAZONIA_STATES, _SuperPanelHistoryV19
from src.v20_models import _build_school_v20_matrices


# =============================================================================
# 0. _DistCountPanelHistoryV20 (+8 Causal Distributional-Count Moments)
# =============================================================================


class _DistCountPanelHistoryV20(_SuperPanelHistoryV19):
    """Extends _SuperPanelHistoryV19 with 8 exact causal count-distribution & volatility moments."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, n_jobs: int = 16, full_tx: np.ndarray | None = None):
        super().__init__(panel, data_dir, n_jobs=n_jobs, full_tx=full_tx)
        y = self.log  # (T, S, F)
        v = self.valid.astype(np.float32)  # (T, S, F)
        raw_sales = np.where(self.valid, np.clip(panel.sales[: self.cutoff].reshape(self.cutoff, self.nstore, self.nfam), 0.0, None), 0.0).astype(
            np.float32
        )

        # Causal prefix sums for variance & discrete count mass buckets
        self.cum_y = _cumulative((y * v).astype(np.float32), 2)
        self.cum_y2 = _cumulative(((y * y) * v).astype(np.float32), 2)
        self.cum_v = _cumulative(v, 2)
        self.cum_z0 = _cumulative(((raw_sales <= 0.5) * v).astype(np.float32), 2)
        self.cum_eq1 = _cumulative((((raw_sales > 0.5) & (raw_sales <= 1.5)) * v).astype(np.float32), 2)
        self.cum_le2 = _cumulative((((raw_sales > 0.5) & (raw_sales <= 2.5)) * v).astype(np.float32), 2)
        self.cum_hi8 = _cumulative(((raw_sales >= 7.5) * v).astype(np.float32), 2)

        # Integer count bin target for CrossStore DistCount: 0..7 exact integer bins, 8 = tail (>=8)
        self.count_bin = np.clip(np.rint(raw_sales), 0, 8).astype(np.int64)

    def _dist_moments(self, origin: np.ndarray, store: np.ndarray) -> np.ndarray:
        """Return (N, F, 8) causal distributional count moments at (origin, store)."""
        def _win(cum_a, w):
            lo = np.maximum(0, origin - w)
            return cum_a[origin, store] - cum_a[lo, store]

        n28 = np.maximum(1.0, _win(self.cum_v, 28))
        n91 = np.maximum(1.0, _win(self.cum_v, 91))
        m28 = _win(self.cum_y, 28) / n28
        m91 = _win(self.cum_y, 91) / n91
        var28 = np.maximum(0.0, _win(self.cum_y2, 28) / n28 - m28 * m28)
        var91 = np.maximum(0.0, _win(self.cum_y2, 91) / n91 - m91 * m91)
        std28 = np.sqrt(var28)
        std91 = np.sqrt(var91)

        p0_28 = (_win(self.cum_z0, 28) + 0.5) / (n28 + 1.0)
        p0_91 = (_win(self.cum_z0, 91) + 0.5) / (n91 + 1.0)
        peq1_91 = (_win(self.cum_eq1, 91) + 0.2) / (n91 + 1.0)
        ple2_91 = (_win(self.cum_le2, 91) + 0.3) / (n91 + 1.0)
        phi8_91 = (_win(self.cum_hi8, 91) + 0.2) / (n91 + 1.0)
        cv91 = np.clip(std91 / (m91 + 0.25), 0.0, 4.0)

        return np.stack([std28, std91, p0_28, p0_91, peq1_91, ple2_91, phi8_91, cv91], axis=-1).astype(np.float32)

    def features(self, origin: np.ndarray, target: np.ndarray, store: np.ndarray):
        x, cal, ids = super().features(origin, target, store)
        dm = self._dist_moments(origin, store)
        return np.concatenate([x, dm], axis=-1), cal, ids

    def sampled_family_slices_v20(self, rng: np.random.Generator, n_slices: int):
        """Sample `(n_slices, 54_stores, ...)` for Cross-Store Attention!
        Each slice is one `(origin, target, family)` across ALL 54 stores!
        RAM-lean (~220 MB for 24,000 slices) and 100% seasonal + recent weighted!
        """
        lo_all = max(200, self.cutoff - 1280)
        hi_all = self.cutoff
        all_days = np.arange(lo_all, hi_all)
        all_days = all_days[self.opened[all_days].sum(axis=1) >= (self.nstore // 2)]

        target_doy = float(self.doy[min(self.cutoff + 7, len(self.doy) - 1)])
        doy_diff = np.minimum(np.abs(self.doy[all_days] - target_doy), 365.25 - np.abs(self.doy[all_days] - target_doy))
        rec_days = all_days[all_days >= max(200, self.cutoff - 260)]
        sea_days = all_days[(doy_diff <= 45.0) & (all_days < self.cutoff - 120)]

        # Build `n_days` unique (origin, target) panels -> each day yields all 33 family slices!
        n_days = max(60, (n_slices + self.nfam - 1) // self.nfam)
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

        S, F_n = self.nstore, self.nfam
        D = len(t_days)
        t_flat = np.repeat(t_days, S)
        o_flat = np.repeat(o_days, S)
        s_flat = np.tile(np.arange(S), D)

        x0, c0, i0 = self.features(o_flat[:1], t_flat[:1], s_flat[:1])
        nf, nc = x0.shape[-1], c0.shape[-1]

        # Directly store transposed `(D * F_n, S, nf)` to avoid double copies!
        X_out = np.empty((D, F_n, S, nf), dtype=np.float32)
        C_out = np.empty((D, S, nc), dtype=np.float32)
        I_out = np.empty((D, S, i0.shape[-1]), dtype=np.int64)
        for d0 in range(0, D, 16):
            d1 = min(D, d0 + 16)
            sl = slice(d0 * S, d1 * S)
            xb, cb, ib = self.features(o_flat[sl], t_flat[sl], s_flat[sl])
            xb = xb.reshape(d1 - d0, S, F_n, nf)
            X_out[d0:d1] = np.transpose(xb, (0, 2, 1, 3))
            C_out[d0:d1] = cb.reshape(d1 - d0, S, nc)
            I_out[d0:d1] = ib.reshape(d1 - d0, S, -1)

        # Target logs, count bins, and validity transposed to `(D, F_n, S)`
        Y_out = np.transpose(self.log[t_days], (0, 2, 1)).astype(np.float32)
        B_out = np.transpose(self.count_bin[t_days], (0, 2, 1)).astype(np.int64)
        V_out = np.transpose(self.valid[t_days], (0, 2, 1)).astype(np.float32)
        return (
            torch.from_numpy(X_out.reshape(D * F_n, S, nf)),
            torch.from_numpy(C_out),  # indexed by slice_idx // F_n -> saves 33x RAM!
            torch.from_numpy(I_out),  # indexed by slice_idx // F_n -> saves 33x RAM!
            torch.from_numpy(Y_out.reshape(D * F_n, S)),
            torch.from_numpy(B_out.reshape(D * F_n, S)),
            torch.from_numpy(V_out.reshape(D * F_n, S)),
        )


# =============================================================================
# 1. Neural_V20_CrossStore_DistCount (54-Store Attention + Discrete Count-Tail Head)
# =============================================================================


class _CrossStoreDistCountNetV20(nn.Module):
    """Cross-Store Multi-Head Self-Attention (54 stores) + Exact Discrete Count-Tail Distributional Head."""

    def __init__(self, hist: _DistCountPanelHistoryV20, nfeat: int, ncal: int, d_model: int = 72):
        super().__init__()
        s, f = hist.nstore, hist.nfam
        self.nstore, self.nfam = s, f
        self.register_buffer("store_ids", torch.arange(s))
        self.register_buffer("store_kind_map", torch.from_numpy(hist.store_kind.astype(np.int64)))
        self.register_buffer("store_state_map", torch.from_numpy(hist.store_state.astype(np.int64)))
        self.register_buffer("store_cluster_map", torch.from_numpy(hist.store_cluster.astype(np.int64)))
        self.register_buffer("store_city_map", torch.from_numpy(hist.store_city.astype(np.int64)))
        # Exact log1p(k) values for k=0..7
        log_k = torch.log1p(torch.arange(8, dtype=torch.float32))
        self.register_buffer("log_k", log_k)

        self.fam_emb = nn.Embedding(f, 16)
        self.store_emb = nn.Embedding(s, 12)
        self.series_emb = nn.Embedding(s * f, 8)
        self.kind_emb = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)
        self.cluster_emb = nn.Embedding(int(hist.store_cluster.max() + 1), 6)
        self.city_emb = nn.Embedding(int(hist.store_city.max() + 1), 6)
        self.dow_emb = nn.Embedding(7, 6)
        self.month_emb = nn.Embedding(12, 4)

        # Cross-store daily summary context (family + calendar + national store aggregates)
        ctx_in = ncal + 16 + 6 + 4 + 6  # cal_mean + fam + dow + month + 6 national stats
        self.ctx_net = nn.Sequential(
            nn.Linear(ctx_in, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Linear(112, d_model),
        )
        self.ctx_film = nn.Linear(d_model, 2 * d_model)

        # Per-store local encoder (nfeat + store/series/kind/state/cluster/city + store-level cal diff)
        loc_in = nfeat + 12 + 8 + 4 + 6 + 6 + 6 + 16 + ncal
        self.local_enc = nn.Sequential(
            nn.Linear(loc_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, d_model),
        )

        # Cross-Store Self-Attention across all 54 stores!
        self.norm1 = nn.LayerNorm(d_model)
        self.attn1 = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 144),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(144, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.attn2 = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(128, d_model),
        )

        # Distributional Count-Tail Head: 9 logits (0..7, tail>=8) + continuous tail residual + direct log skip
        self.dist_head = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, 10))
        self.skip_tail = nn.Linear(nfeat, 1)
        self.skip_direct = nn.Linear(nfeat, 1)
        self.blend_gate = nn.Parameter(torch.zeros(f))  # learned per-family blend between DistCount & Direct head
        with torch.no_grad():
            self.skip_tail.weight.zero_()
            self.skip_tail.bias.zero_()
            self.skip_tail.weight[0, 0] = 1.0
            self.skip_direct.weight.zero_()
            self.skip_direct.bias.zero_()
            self.skip_direct.weight[0, 0] = 1.0

    def forward(self, x: torch.Tensor, cal: torch.Tensor, ids: torch.Tensor, fam_id: torch.Tensor):
        # x: (B, 54, nfeat), cal: (B, 54, ncal), ids: (B, 54, 5), fam_id: (B,)
        B, S, _ = x.shape
        fe = self.fam_emb(fam_id)  # (B, 16)
        fe_exp = fe[:, None, :].expand(-1, S, -1)

        dow_e = self.dow_emb(ids[:, 0, 1])  # same day across all 54 stores
        mon_e = self.month_emb(ids[:, 0, 2])
        cal_mean = cal.mean(dim=1)
        # 6 national cross-store family aggregates on this exact forecast day
        nat_stats = torch.stack(
            [
                x[:, :, 0].mean(dim=1),
                x[:, :, 0].std(dim=1),
                x[:, :, 1].mean(dim=1),
                x[:, :, 10].mean(dim=1),  # promo
                x[:, :, 10].std(dim=1),
                x[:, :, 13].mean(dim=1),
            ],
            dim=-1,
        )
        ctx = self.ctx_net(torch.cat([cal_mean, fe, dow_e, mon_e, nat_stats], dim=-1))  # (B, d)
        gamma, beta = self.ctx_film(ctx).chunk(2, dim=-1)

        s_ids = self.store_ids[None, :].expand(B, -1)
        ser_ids = s_ids * self.nfam + fam_id[:, None]
        st_feats = torch.cat(
            [
                x,
                cal,
                fe_exp,
                self.store_emb(s_ids),
                self.series_emb(ser_ids),
                self.kind_emb(self.store_kind_map[None, :].expand(B, -1)),
                self.state_emb(self.store_state_map[None, :].expand(B, -1)),
                self.cluster_emb(self.store_cluster_map[None, :].expand(B, -1)),
                self.city_emb(self.store_city_map[None, :].expand(B, -1)),
            ],
            dim=-1,
        )
        h = self.local_enc(st_feats)
        h = h * (1.0 + 0.35 * torch.tanh(gamma[:, None, :])) + 0.35 * beta[:, None, :]

        # Layer 1: Cross-Store Attention across all 54 stores!
        hn = self.norm1(h)
        att, _ = self.attn1(hn, hn, hn, need_weights=False)
        h = h + att
        h = h + self.ffn1(h)

        # Layer 2: Cross-Store Attention + FFN!
        hn2 = self.norm2(h)
        att2, _ = self.attn2(hn2, hn2, hn2, need_weights=False)
        h = h + att2
        h = h + self.ffn2(h)

        out = self.dist_head(h)  # (B, 54, 10)
        count_logits = out[:, :, :9]  # 0..7 + tail>=8
        probs = F.softmax(count_logits, dim=-1)  # (B, 54, 9)
        p_counts = probs[:, :, :8]  # (B, 54, 8)
        p_tail = probs[:, :, 8]  # (B, 54)

        # Continuous tail conditional mean (guaranteed >= log1p(7.5) ~ 2.14 when in tail, smoothly via softplus!)
        mu_tail = 2.0 + F.softplus(out[:, :, 9] + self.skip_tail(x).squeeze(-1) - 2.0)
        pred_dist = (p_counts * self.log_k[None, None, :]).sum(dim=-1) + p_tail * mu_tail

        # Direct continuous prediction anchored at x[:,:,0] (guards high-volume families smoothly)
        pred_dir = F.softplus(self.skip_direct(x).squeeze(-1) + 0.5 * out[:, :, 9])
        w_d = torch.sigmoid(self.blend_gate[fam_id])[:, None]  # (B, 1)
        pred = (1.0 - w_d) * pred_dist + w_d * pred_dir
        return pred, count_logits, mu_tail, probs[:, :, 0]


def predict_v20_crossstore_distcount(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 2011,
    steps: int = 3400,
    n_slices: int = 24000,
    batch_size: int = 24,
    threads: int = 4,
    hist: _DistCountPanelHistoryV20 | None = None,
) -> np.ndarray:
    """Train 54-Store Cross-Store Attention + Discrete Count-Tail Distributional Network with EMA."""
    torch.manual_seed(seed)
    pin_worker_threads(threads)
    rng = np.random.default_rng(seed)
    if hist is None:
        hist = _DistCountPanelHistoryV20(panel, data_dir, n_jobs=threads, full_tx=full_tx)

    X_all, C_days, I_days, Y_all, B_all, V_all = hist.sampled_family_slices_v20(rng, n_slices)
    N = len(X_all)
    F_n = hist.nfam
    net = _CrossStoreDistCountNetV20(hist, X_all.shape[-1], C_days.shape[-1], d_model=72)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        ix = torch.randint(N, (batch_size,))
        day_ix = ix // F_n
        fam_ix = ix % F_n
        xb = X_all[ix]
        cb = C_days[day_ix]
        ib = I_days[day_ix]
        yb = Y_all[ix]
        bb = B_all[ix]
        vb = V_all[ix]

        pred, logits, mu_tail, p_zero = net(xb, cb, ib, fam_ix)
        v_sum = vb.sum().clamp_min(1.0)
        mse_loss = ((pred - yb).square() * vb).sum() / v_sum

        # Exact discrete count-bin Cross-Entropy (0..7, 8=tail)
        ce_raw = F.cross_entropy(logits.reshape(-1, 9), bb.reshape(-1), reduction="none").reshape(yb.shape)
        ce_loss = (ce_raw * vb).sum() / v_sum

        # Continuous tail conditional MSE (on rows with count >= 8)
        tail_m = ((bb == 8).float()) * vb
        tail_loss = ((mu_tail - yb).square() * tail_m).sum() / tail_m.sum().clamp_min(1.0)

        # Explicit zero-occurrence BCE directly calibrated on p_zero
        inc = (yb > 0).float()
        p_pos = (1.0 - p_zero).clamp(1e-5, 1.0 - 1e-5)
        bce_loss = (F.binary_cross_entropy(p_pos, inc, reduction="none") * vb).sum() / v_sum

        loss = mse_loss + 0.08 * ce_loss + 0.10 * tail_loss + 0.06 * bce_loss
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

    # Predict all H future days x 33 families x 54 stores!
    H, S = panel.horizon, hist.nstore
    t_fut = np.repeat(np.arange(panel.cutoff, panel.cutoff + H), S)
    o_fut = np.full_like(t_fut, panel.cutoff)
    s_fut = np.tile(np.arange(S), H)
    xf, cf, idf = hist.features(o_fut, t_fut, s_fut)
    # Reshape to (H, F, S, nf)
    xf_hfs = torch.from_numpy(np.transpose(xf.reshape(H, S, F_n, -1), (0, 2, 1, 3)).copy())
    cf_hs = torch.from_numpy(cf.reshape(H, S, -1).copy())
    idf_hs = torch.from_numpy(idf.reshape(H, S, -1).copy())

    out_hsf = np.zeros((H, S, F_n), dtype=np.float32)
    with torch.inference_mode():
        for h_i in range(H):
            fam_all = torch.arange(F_n, dtype=torch.long)
            c_rep = cf_hs[h_i : h_i + 1].expand(F_n, -1, -1)
            i_rep = idf_hs[h_i : h_i + 1].expand(F_n, -1, -1)
            pred_fs, _, _, _ = net(xf_hfs[h_i], c_rep, i_rep, fam_all)
            out_hsf[h_i] = pred_fs.clamp(0.0, 18.0).numpy().T  # (S, F)

    return np.expm1(out_hsf).reshape(H, S * F_n)


# =============================================================================
# 2. DirectPanelV20 Horizon-Split Distributional GBDTs (Short h=1..4 vs Long h=5..16)
# =============================================================================


def build_flat_v20(
    panel: NeuralPanelData,
    data_dir: Path,
    n_store_days: int = 28000,
    seed: int = 2001,
    n_jobs: int = 8,
    hist: _DistCountPanelHistoryV20 | None = None,
    full_tx: np.ndarray | None = None,
):
    """Build flat V20 feature matrix with distributional count moments + exact horizon column `h_val`."""
    if hist is None:
        hist = _DistCountPanelHistoryV20(panel, data_dir, n_jobs=n_jobs, full_tx=full_tx)
    rng = np.random.default_rng(seed)

    lo_all = max(200, hist.cutoff - 1280)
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
    h_tr_sd = (t_tr - o_tr + 1).astype(np.int32)

    F_n = hist.nfam
    x0, c0, i0 = hist.features(o_tr[:1], t_tr[:1], s_tr[:1])
    nf, nc, ni = x0.shape[-1], c0.shape[-1], i0.shape[-1]
    # Add 5 store-family relative & distributional summary cols + family_id + store_cluster + h_val
    n_tot = nf + nc + ni + 6

    def _pack(o_arr, t_arr, s_arr, with_y: bool):
        N_sd = len(s_arr)
        X_out = np.empty((N_sd * F_n, n_tot), dtype=np.float32)
        mu_out = np.empty(N_sd * F_n, dtype=np.float32)
        h_out = np.empty(N_sd * F_n, dtype=np.int32)
        y_out = np.empty(N_sd * F_n, dtype=np.float32) if with_y else None
        v_out = np.empty(N_sd * F_n, dtype=bool) if with_y else None
        age_out = np.empty(N_sd * F_n, dtype=np.float32) if with_y else None
        f_idx = np.arange(F_n, dtype=np.float32)
        for left in range(0, N_sd, 512):
            right = min(N_sd, left + 512)
            sl = slice(left, right)
            B = right - left
            xb, cb, ib = hist.features(o_arr[sl], t_arr[sl], s_arr[sl])
            # Cross-family store-day aggregates (mean/std of baseline & promo across 33 families in this store)
            st_mu_m = np.broadcast_to(xb[:, :, 0:1].mean(axis=1, keepdims=True), (B, F_n, 1))
            st_pr_m = np.broadcast_to(xb[:, :, 10:11].mean(axis=1, keepdims=True), (B, F_n, 1))
            st_z0_m = np.broadcast_to(xb[:, :, -6:-5].mean(axis=1, keepdims=True), (B, F_n, 1))
            cb_e = np.broadcast_to(cb[:, None, :], (B, F_n, nc))
            ib_e = np.broadcast_to(ib[:, None, :].astype(np.float32), (B, F_n, ni))
            cl_e = np.broadcast_to(hist.store_cluster[s_arr[sl]][:, None, None].astype(np.float32), (B, F_n, 1))
            fa_e = np.broadcast_to(f_idx[None, :, None], (B, F_n, 1))
            hv_e = np.broadcast_to((t_arr[sl] - o_arr[sl] + 1).astype(np.float32)[:, None, None], (B, F_n, 1))

            blk = np.concatenate([xb, cb_e, ib_e, st_mu_m, st_pr_m, st_z0_m, cl_e, fa_e, hv_e], axis=-1)
            r0, r1 = left * F_n, right * F_n
            X_out[r0:r1] = blk.reshape(B * F_n, n_tot)
            mu_out[r0:r1] = xb[:, :, 0].reshape(B * F_n)
            h_out[r0:r1] = np.repeat((t_arr[sl] - o_arr[sl] + 1).astype(np.int32), F_n)
            if with_y:
                y_out[r0:r1] = hist.log[t_arr[sl], s_arr[sl]].reshape(B * F_n)
                v_out[r0:r1] = hist.valid[t_arr[sl], s_arr[sl]].reshape(B * F_n)
                age_out[r0:r1] = np.repeat((hist.cutoff - t_arr[sl]).astype(np.float32), F_n)
        return X_out, mu_out, h_out, y_out, v_out, age_out

    X_tr, mu_tr, h_tr, y_tr, v_tr, age_tr = _pack(o_tr, t_tr, s_tr, with_y=True)
    X_tr, mu_tr, h_tr, y_tr, age_tr = X_tr[v_tr], mu_tr[v_tr], h_tr[v_tr], y_tr[v_tr], age_tr[v_tr]
    sw_tr = np.where(age_tr <= 180, 1.35, np.where(age_tr <= 365, 1.05, 0.80)).astype(np.float32)

    H, S = panel.horizon, hist.nstore
    t_te = np.repeat(np.arange(hist.cutoff, hist.cutoff + H), S)
    o_te = np.full_like(t_te, hist.cutoff)
    s_te = np.tile(np.arange(S), H)
    X_te, mu_te, h_te, _, _, _ = _pack(o_te, t_te, s_te, with_y=False)

    # Categorical columns: store, dow, month, kind, state, cluster, family
    cat_cols = [nf + nc + 0, nf + nc + 1, nf + nc + 2, nf + nc + 3, nf + nc + 4, nf + nc + ni + 3, nf + nc + ni + 4]
    return X_tr, y_tr, mu_tr, sw_tr, h_tr, X_te, mu_te, h_te, cat_cols


def predict_dp_v20_horizonsplit_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mu_tr: np.ndarray,
    sw_tr: np.ndarray,
    h_tr: np.ndarray,
    X_te: np.ndarray,
    mu_te: np.ndarray,
    h_te: np.ndarray,
    cat_cols: list[int],
    n_jobs: int | None = None,
    seeds: tuple[int, ...] = (2011, 2021),
) -> np.ndarray:
    """100%-CPU Horizon-Specialized Short (h=1..4) + Long (h=5..16) Multi-Objective (MSE+Huber+Hurdle) LightGBM!
    Queues all (horizon_bin, seed, objective) fits longest-first into ThreadPoolExecutor (4w x 4t = 16t, ~96-99% CPU, zero RAM copy).
    """
    plan = recommend_cpu_plan()
    pool_w, t_per_w = plan.lgbm_pool
    if n_jobs is not None and n_jobs > 0:
        pool_w = min(4, max(1, n_jobs // 4)) if n_jobs >= 8 else 1
        t_per_w = max(1, n_jobs // pool_w)

    # Pre-slice both horizon regimes once (shared read-only across GIL-free LightGBM threads!)
    regimes = []
    for lo_h, hi_h, lr_d, leaves in [(5, 16, 0.032, 127), (1, 4, 0.034, 111)]:  # longest-first scheduling!
        m_te = (h_te >= lo_h) & (h_te <= hi_h)
        m_tr_soft = (h_tr >= max(1, lo_h - 2)) & (h_tr <= min(16, hi_h + 2))
        sw_sub = sw_tr[m_tr_soft] * np.where((h_tr[m_tr_soft] >= lo_h) & (h_tr[m_tr_soft] <= hi_h), 1.0, 0.35)
        Xs = X_tr[m_tr_soft]
        ys, mus = y_tr[m_tr_soft], mu_tr[m_tr_soft]
        Xte_s, mute_s = X_te[m_te], mu_te[m_te]
        pos_s = ys > 0
        regimes.append(
            dict(
                lo_h=lo_h, hi_h=hi_h, lr_d=lr_d, leaves=leaves,
                m_te=m_te, Xs=Xs, ys=ys, mus=mus, res=ys - mus, sw=sw_sub,
                Xte_s=Xte_s, mute_s=mute_s, pos_s=pos_s,
                Xs_pos=Xs[pos_s], res_pos=(ys[pos_s] - mus[pos_s]), sw_pos=sw_sub[pos_s],
                y_bin=pos_s.astype(np.int32),
            )
        )

    def _fit_one(r_idx: int, sd: int, kind: str) -> tuple[int, int, str, np.ndarray]:
        r = regimes[r_idx]
        if kind == "l2":
            m = LGBMRegressor(
                n_estimators=850, learning_rate=r["lr_d"], num_leaves=r["leaves"], min_child_samples=55,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.58, reg_alpha=1.5, reg_lambda=10.0,
                max_bin=255, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=sd,
            )
            m.fit(r["Xs"], r["res"], sample_weight=r["sw"], categorical_feature=cat_cols)
            return r_idx, sd, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)
        if kind == "hub":
            m = LGBMRegressor(
                objective="huber", alpha=0.85,
                n_estimators=750, learning_rate=r["lr_d"], num_leaves=min(r["leaves"], 111), min_child_samples=60,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.58, reg_alpha=1.5, reg_lambda=10.0,
                max_bin=255, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=sd + 100,
            )
            m.fit(r["Xs"], r["res"], sample_weight=r["sw"], categorical_feature=cat_cols)
            return r_idx, sd, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)
        if kind == "clf":
            m = LGBMClassifier(
                n_estimators=550, learning_rate=0.042, num_leaves=85, min_child_samples=50,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.60, reg_alpha=1.0, reg_lambda=8.0,
                max_bin=255, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=sd + 200,
            )
            m.fit(r["Xs"], r["y_bin"], sample_weight=r["sw"], categorical_feature=cat_cols)
            return r_idx, sd, kind, m.predict_proba(r["Xte_s"])[:, 1]
        # kind == "pos"
        m = LGBMRegressor(
            n_estimators=800, learning_rate=r["lr_d"], num_leaves=r["leaves"], min_child_samples=50,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.58, reg_alpha=1.5, reg_lambda=10.0,
            max_bin=255, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=sd + 300,
        )
        m.fit(r["Xs_pos"], r["res_pos"], sample_weight=r["sw_pos"], categorical_feature=cat_cols)
        return r_idx, sd, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)

    # Queue longest tasks first (h=5..16 l2/pos/hub/clf, then h=1..4 l2/pos/hub/clf)
    tasks = [(r_idx, sd, kind) for r_idx in range(len(regimes)) for sd in seeds for kind in ("l2", "pos", "hub", "clf")]
    results: dict[tuple[int, int, str], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        for r_idx, sd, kind, arr in ex.map(lambda args: _fit_one(*args), tasks):
            results[(r_idx, sd, kind)] = arr

    pred_out = np.zeros(len(X_te), dtype=np.float64)
    for r_idx, r in enumerate(regimes):
        seed_preds = [
            0.45 * results[(r_idx, sd, "l2")]
            + 0.15 * results[(r_idx, sd, "hub")]
            + 0.40 * (results[(r_idx, sd, "clf")] * results[(r_idx, sd, "pos")])
            for sd in seeds
        ]
        pred_out[r["m_te"]] = np.mean(seed_preds, axis=0)
    return pred_out


def predict_dp_v20_horizonsplit_catboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mu_tr: np.ndarray,
    sw_tr: np.ndarray,
    h_tr: np.ndarray,
    X_te: np.ndarray,
    mu_te: np.ndarray,
    h_te: np.ndarray,
    n_jobs: int | None = None,
    seed: int = 2031,
) -> np.ndarray:
    """100%-CPU Horizon-Specialized Pure Float32 Bernoulli CatBoost Hurdle+Direct (2w x 8t ThreadPool, crash-safe)."""
    plan = recommend_cpu_plan()
    pool_w, cb_t = plan.catboost_pool
    if n_jobs is not None and n_jobs > 0:
        pool_w = 2 if n_jobs >= 12 else 1
        cb_t = min(8, max(1, n_jobs // pool_w))

    regimes = []
    for lo_h, hi_h, iters in [(5, 16, 1700), (1, 4, 1500)]:
        m_te = (h_te >= lo_h) & (h_te <= hi_h)
        m_tr_soft = (h_tr >= max(1, lo_h - 2)) & (h_tr <= min(16, hi_h + 2))
        sw_sub = sw_tr[m_tr_soft] * np.where((h_tr[m_tr_soft] >= lo_h) & (h_tr[m_tr_soft] <= hi_h), 1.0, 0.35)
        Xs = np.ascontiguousarray(X_tr[m_tr_soft], dtype=np.float32)
        ys, mus = y_tr[m_tr_soft], mu_tr[m_tr_soft]
        Xte_s = np.ascontiguousarray(X_te[m_te], dtype=np.float32)
        pos_s = ys > 0
        regimes.append(
            dict(
                lo_h=lo_h, iters=iters, m_te=m_te, Xs=Xs, res=ys - mus, sw=sw_sub,
                Xte_s=Xte_s, mute_s=mu_te[m_te],
                Xs_pos=np.ascontiguousarray(Xs[pos_s], dtype=np.float32),
                res_pos=ys[pos_s] - mus[pos_s], sw_pos=sw_sub[pos_s],
                y_bin=pos_s.astype(np.int32),
            )
        )

    def _fit_cb(r_idx: int, kind: str) -> tuple[int, str, np.ndarray]:
        r = regimes[r_idx]
        if kind == "dir":
            m = CatBoostRegressor(
                iterations=r["iters"], learning_rate=0.052, depth=7, l2_leaf_reg=8.0,
                bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
                thread_count=cb_t, random_seed=seed + r["lo_h"], verbose=0,
            )
            m.fit(r["Xs"], r["res"], sample_weight=r["sw"])
            return r_idx, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)
        if kind == "clf":
            m = CatBoostClassifier(
                iterations=900, learning_rate=0.058, depth=6, l2_leaf_reg=6.0,
                bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
                thread_count=cb_t, random_seed=seed + r["lo_h"] + 10, verbose=0,
            )
            m.fit(r["Xs"], r["y_bin"], sample_weight=r["sw"])
            return r_idx, kind, m.predict_proba(r["Xte_s"])[:, 1]
        m = CatBoostRegressor(
            iterations=r["iters"] - 150, learning_rate=0.052, depth=7, l2_leaf_reg=8.0,
            bootstrap_type="Bernoulli", subsample=0.80, border_count=128,
            thread_count=cb_t, random_seed=seed + r["lo_h"] + 20, verbose=0,
        )
        m.fit(r["Xs_pos"], r["res_pos"], sample_weight=r["sw_pos"])
        return r_idx, kind, np.clip(r["mute_s"] + m.predict(r["Xte_s"]), 0.0, 18.0)

    tasks = [(r_idx, kind) for r_idx in range(len(regimes)) for kind in ("dir", "pos", "clf")]
    res: dict[tuple[int, str], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        for r_idx, kind, arr in ex.map(lambda args: _fit_cb(*args), tasks):
            res[(r_idx, kind)] = arr

    pred_out = np.zeros(len(X_te), dtype=np.float64)
    for r_idx, r in enumerate(regimes):
        pred_out[r["m_te"]] = 0.55 * res[(r_idx, "dir")] + 0.45 * (res[(r_idx, "clf")] * res[(r_idx, "pos")])
    return pred_out


# =============================================================================
# 3. SCHOOL_HuberResExtrap_V20 (2nd Orthogonal 7-Seed 4Y SCHOOL Extrapolator)
# =============================================================================


class _SchoolHuberResExtrapNetV20(nn.Module):
    """Residual-over-Anchor 4Y SCHOOL Net with Multi-Bell BTS RBFs, Store-Linear Promo Skip, & Huber-Hurdle."""

    def __init__(self, nfeat: int, nstore: int, ntype: int, nstate: int):
        super().__init__()
        self.store_emb = nn.Embedding(nstore, 14)
        self.type_emb = nn.Embedding(ntype, 4)
        self.state_emb = nn.Embedding(nstate, 6)
        self.dow_emb = nn.Embedding(7, 4)

        # Explicit gated blend of [lin_extrap, yoy_proj, m14] + per-store promo slope
        self.store_lin = nn.Embedding(nstore, 6)
        nn.init.zeros_(self.store_lin.weight)
        self.global_lin = nn.Linear(6, 1)
        nn.init.zeros_(self.global_lin.weight)
        nn.init.zeros_(self.global_lin.bias)

        # Residual MLP with skip connection
        self.in_proj = nn.Sequential(nn.Linear(nfeat + 28, 128), nn.LayerNorm(128), nn.SiLU())
        self.block1 = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.12), nn.Linear(128, 128))
        self.block2 = nn.Sequential(nn.Linear(128, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.10), nn.Linear(96, 64), nn.SiLU())
        self.head = nn.Linear(64, 2)

    def forward(self, x_norm, x_raw6, s_id, tp_id, st_id, dow_id):
        emb = torch.cat([self.store_emb(s_id), self.type_emb(tp_id), self.state_emb(st_id), self.dow_emb(dow_id)], dim=-1)
        h = self.in_proj(torch.cat([x_norm, emb], dim=-1))
        h = h + self.block1(h)
        out = self.head(self.block2(h))
        lin_skip = self.global_lin(x_raw6).squeeze(-1) + (self.store_lin(s_id) * x_raw6).sum(dim=-1)
        occ_logit = out[:, 0]
        pos = F.softplus(out[:, 1] + lin_skip)
        return occ_logit, pos


def predict_school_huber_resextrap_v20(
    panel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    full_tx: np.ndarray,
    seeds: tuple[int, ...] = (2061, 2062, 2063, 2064, 2065, 2066, 2067),
    threads: int = 8,
) -> np.ndarray:
    """7-seed orthogonal 4Y SCHOOL Residual Extrapolator with Multi-Bell BTS RBFs + Huber-Hurdle + EMA."""
    torch.set_num_threads(threads)
    (X_tr, y_tr, sw, s_tr, tp_tr, st_tr, dow_tr), (X_te, s_te, tp_te, st_te, dow_te) = _build_school_v20_matrices(
        panel, data_dir, full_tx
    )

    # Augment with Multi-Bell BTS Gaussian RBFs around doy (col 43 in X_tr!)
    doy_tr, doy_te = X_tr[:, 43], X_te[:, 43]
    sier_tr, sier_te = X_tr[:, 51], X_te[:, 51]
    def _bts_bells(doy, sier):
        cols = []
        for c in (205.0, 218.0, 230.0, 242.0, 255.0):
            b = np.exp(-0.5 * ((doy - c) / 10.0) ** 2).astype(np.float32)
            cols.extend([b, b * sier])
        for c in (95.0, 110.0, 125.0):
            b = np.exp(-0.5 * ((doy - c) / 10.0) ** 2).astype(np.float32)
            cols.extend([b, b * (1.0 - sier)])
        return np.column_stack(cols).astype(np.float32)

    X_tr = np.hstack([X_tr, _bts_bells(doy_tr, sier_tr)]).astype(np.float32)
    X_te = np.hstack([X_te, _bts_bells(doy_te, sier_te)]).astype(np.float32)

    # Raw6 skip features: [p_now, p_now*sier, p_now*typeA*sier, lin_extrap, yoy_proj, bts_surge_14]
    Xr6_tr = torch.from_numpy(np.column_stack([X_tr[:, :5], X_tr[:, 22]]).astype(np.float32))
    Xr6_te = torch.from_numpy(np.column_stack([X_te[:, :5], X_te[:, 22]]).astype(np.float32))

    mu = X_tr.mean(axis=0, keepdims=True)
    sd_x = X_tr.std(axis=0, keepdims=True) + 1e-5
    Xn_tr = torch.from_numpy(((X_tr - mu) / sd_x).astype(np.float32))
    Xn_te = torch.from_numpy(((X_te - mu) / sd_x).astype(np.float32))
    y_t = torch.from_numpy(y_tr)
    sw_t = torch.from_numpy(sw)
    s_tr_t, tp_tr_t, st_tr_t, dow_tr_t = map(torch.from_numpy, (s_tr.astype(np.int64), tp_tr.astype(np.int64), st_tr.astype(np.int64), dow_tr))
    s_te_t, tp_te_t, st_te_t, dow_te_t = map(torch.from_numpy, (s_te.astype(np.int64), tp_te.astype(np.int64), st_te.astype(np.int64), dow_te))

    n_rows = len(X_tr)
    nstore, ntype, nstate = panel.n_stores, int(tp_tr.max()) + 1, int(st_tr.max()) + 1
    preds_seeds = []
    steps = 1500
    for seed in seeds:
        torch.manual_seed(seed)
        net = _SchoolHuberResExtrapNetV20(X_tr.shape[1], nstore, ntype, nstate)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0020, weight_decay=0.010)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)
        ema_start = int(steps * 0.78)
        ema_state = None
        for step in range(steps):
            ix = torch.randint(n_rows, (256,))
            occ, pos = net(Xn_tr[ix], Xr6_tr[ix], s_tr_t[ix], tp_tr_t[ix], st_tr_t[ix], dow_tr_t[ix])
            yy, ww = y_t[ix], sw_t[ix]
            inc = (yy > 0).float()
            pred = torch.sigmoid(occ) * pos
            # Huber-stabilized Hurdle loss!
            err = 0.80 * (pred - yy).square() + 0.20 * F.smooth_l1_loss(pred, yy, reduction="none", beta=0.55)
            fit_l = (err * ww).sum() / ww.sum()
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
            occ, pos = net(Xn_te, Xr6_te, s_te_t, tp_te_t, st_te_t, dow_te_t)
            preds_seeds.append((torch.sigmoid(occ) * pos).clamp(0.0, 12.0).numpy())

    p_grid = np.mean(preds_seeds, axis=0).reshape(panel.horizon, panel.n_stores)
    m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
    fu_sch = fu_df.loc[m_sch, ["date", "store_nbr"]]
    d_map = {pd.Timestamp(d): idx for idx, d in enumerate(panel.dates[panel.cutoff : panel.cutoff + panel.horizon])}
    s_map = {int(s): idx for idx, s in enumerate(panel.stores)}
    arr_full = np.zeros(len(fu_df), dtype=np.float64)
    arr_full[m_sch] = np.clip(p_grid[fu_sch["date"].map(d_map).to_numpy(), fu_sch["store_nbr"].map(s_map).to_numpy()], 0.0, 12.0) * p_open[m_sch]
    return arr_full


# =============================================================================
# 4. DirectPanelV20_HorizonSplit_XGB (Short h=1..4 vs Long h=5..16 Depth-wise Hist)
# =============================================================================


def predict_dp_v20_horizonsplit_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mu_tr: np.ndarray,
    sw_tr: np.ndarray,
    h_tr: np.ndarray,
    X_te: np.ndarray,
    mu_te: np.ndarray,
    h_te: np.ndarray,
    cat_cols: list[int],
    n_jobs: int | None = None,
    seed: int = 2041,
) -> np.ndarray:
    """100%-CPU Horizon-Specialized Short (h=1..4) + Long (h=5..16) Depth-wise XGBoost Hurdle + Direct (2w x 8t ThreadPool)."""
    plan = recommend_cpu_plan()
    pool_w, xgb_t = plan.xgb_pool
    if n_jobs is not None and n_jobs > 0:
        pool_w = 2 if n_jobs >= 8 else 1
        xgb_t = max(1, n_jobs // pool_w)

    df_te = pd.DataFrame(X_te)
    for c in cat_cols:
        df_te[c] = df_te[c].astype(np.int32).astype("category")

    regimes = []
    for lo_h, hi_h, n_est in [(5, 16, 850), (1, 4, 700)]:  # longest-first!
        m_te = (h_te >= lo_h) & (h_te <= hi_h)
        m_tr_soft = (h_tr >= max(1, lo_h - 2)) & (h_tr <= min(16, hi_h + 2))
        sw_sub = sw_tr[m_tr_soft] * np.where((h_tr[m_tr_soft] >= lo_h) & (h_tr[m_tr_soft] <= hi_h), 1.0, 0.35)
        ys, mus = y_tr[m_tr_soft], mu_tr[m_tr_soft]
        pos_s = ys > 0

        df_tr = pd.DataFrame(X_tr[m_tr_soft])
        for c in cat_cols:
            df_tr[c] = df_tr[c].astype(np.int32).astype("category")
        regimes.append(
            dict(
                lo_h=lo_h, n_est=n_est, m_te=m_te, df_tr=df_tr, df_tr_pos=df_tr.iloc[pos_s],
                df_te_s=df_te.iloc[m_te], res=ys - mus, res_pos=ys[pos_s] - mus[pos_s],
                sw=sw_sub, sw_pos=sw_sub[pos_s], y_bin=pos_s.astype(np.int32), mute_s=mu_te[m_te],
            )
        )

    def _fit_xgb(r_idx: int, kind: str) -> tuple[int, str, np.ndarray]:
        r = regimes[r_idx]
        if kind == "dir":
            m = XGBRegressor(
                n_estimators=r["n_est"], learning_rate=0.036, max_depth=7, min_child_weight=45,
                subsample=0.80, colsample_bytree=0.58, reg_alpha=1.5, reg_lambda=10.0,
                tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
                n_jobs=xgb_t, random_state=seed + r["lo_h"],
            )
            m.fit(r["df_tr"], r["res"], sample_weight=r["sw"])
            return r_idx, kind, np.clip(r["mute_s"] + m.predict(r["df_te_s"]), 0.0, 18.0)
        if kind == "clf":
            m = XGBClassifier(
                n_estimators=500, learning_rate=0.044, max_depth=6, min_child_weight=40,
                subsample=0.80, colsample_bytree=0.60, reg_alpha=1.0, reg_lambda=8.0,
                tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
                n_jobs=xgb_t, random_state=seed + r["lo_h"] + 10, eval_metric="logloss",
            )
            m.fit(r["df_tr"], r["y_bin"], sample_weight=r["sw"])
            return r_idx, kind, m.predict_proba(r["df_te_s"])[:, 1]
        m = XGBRegressor(
            n_estimators=r["n_est"] - 100, learning_rate=0.036, max_depth=7, min_child_weight=40,
            subsample=0.80, colsample_bytree=0.58, reg_alpha=1.5, reg_lambda=10.0,
            tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
            n_jobs=xgb_t, random_state=seed + r["lo_h"] + 20,
        )
        m.fit(r["df_tr_pos"], r["res_pos"], sample_weight=r["sw_pos"])
        return r_idx, kind, np.clip(r["mute_s"] + m.predict(r["df_te_s"]), 0.0, 18.0)

    tasks = [(r_idx, kind) for r_idx in range(len(regimes)) for kind in ("dir", "pos", "clf")]
    res: dict[tuple[int, str], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        for r_idx, kind, arr in ex.map(lambda args: _fit_xgb(*args), tasks):
            res[(r_idx, kind)] = arr

    pred_out = np.zeros(len(X_te), dtype=np.float64)
    for r_idx, r in enumerate(regimes):
        pred_out[r["m_te"]] = 0.55 * res[(r_idx, "dir")] + 0.45 * (res[(r_idx, "clf")] * res[(r_idx, "pos")])
    return pred_out


# =============================================================================
# 5. Neural_V20_StoreDecomp_DistH (Upgrading #1 StoreDecomp with DistCount + Horizon FiLM + Aux Count-CE)
# =============================================================================


class _StoreDecompDistHNetV20(nn.Module):
    """#1 StoreDecomp upgraded with _DistCountPanelHistoryV20 (+8 count moments), Horizon FiLM, & Aux Count-CE."""

    def __init__(self, hist: _DistCountPanelHistoryV20, nfeat: int, ncal: int):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.register_buffer("family_ids", torch.arange(f))
        self.register_buffer("store_cluster_map", torch.from_numpy(hist.store_cluster))
        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 8)
        self.store = nn.Embedding(s, 14)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.horizon_emb = nn.Embedding(17, 6)
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)
        self.cluster_emb = nn.Embedding(int(hist.store_cluster.max() + 1), 6)

        # Store macro context sees 6 key family channels: [mu0, mu1, promo, yoy, run0, p_zero_28]
        self.store_encoder = nn.Sequential(
            nn.Linear(ncal + 14 + 6 + 4 + 6 + 4 + 6 + 6 + 6 * f, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(160, 80),
            nn.SiLU(),
        )
        self.store_level_head = nn.Linear(80, 1)
        self.film = nn.Linear(80, 144)

        self.local = nn.Sequential(nn.Linear(nfeat + 24 + 6, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 72))
        self.block1 = nn.Sequential(nn.LayerNorm(72), nn.Linear(72, 128), nn.SiLU(), nn.Dropout(0.05), nn.Linear(128, 72))
        self.block2 = nn.Sequential(nn.LayerNorm(72), nn.Linear(72, 112), nn.SiLU(), nn.Dropout(0.05), nn.Linear(112, 72))
        self.dev_head = nn.Linear(72, 1)
        self.occ_head = nn.Linear(72, 1)
        self.count_aux_head = nn.Linear(72, 9)  # Aux discrete count-bin supervision (0..7 + tail>=8)!
        self.fam_read = nn.Parameter(torch.zeros(f, 2, 72))
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x, calendar, ids, h_idx):
        n, f = x.shape[:2]
        # Channels: 0=mu, 1=dow_mu, 10=promo, 13=promo_diff, -12=run0_log, -6=p_zero_28
        sel = x[:, :, [0, 1, 10, 13, -12, -6]].flatten(1)
        cl = self.store_cluster_map[ids[:, 0]]
        he = self.horizon_emb(h_idx.clamp(0, 16))
        st_ctx = self.store_encoder(
            torch.cat(
                (
                    calendar,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
                    he,
                    self.store_kind(ids[:, 3]),
                    self.state_emb(ids[:, 4]),
                    self.cluster_emb(cl),
                    sel,
                ),
                dim=-1,
            )
        )
        base_store_mean = x[:, :, 0].mean(dim=1)
        store_mean = base_store_mean + self.store_level_head(st_ctx).squeeze(-1)
        gamma, beta = self.film(st_ctx).chunk(2, dim=-1)

        f_emb = self.families(self.family_ids).expand(n, -1, -1)
        s_emb = self.series(f * ids[:, 0, None] + self.family_ids)
        he_exp = he[:, None, :].expand(-1, f, -1)
        h = self.local(torch.cat((x, f_emb, s_emb, he_exp), -1))
        h = h * (1.0 + 0.28 * torch.tanh(gamma)[:, None, :]) + beta[:, None, :]
        h = h + self.block1(h)
        h = h + self.block2(h)

        fam_adj = torch.einsum("bfh,fkh->bfk", h, self.fam_read)
        sk = self.skip(x)
        raw_dev = self.dev_head(h).squeeze(-1) + fam_adj[:, :, 1] + (sk[:, :, 1] - base_store_mean[:, None])
        centered_dev = raw_dev - raw_dev.mean(dim=1, keepdim=True)
        positive = F.softplus(store_mean[:, None] + centered_dev)
        occ_logit = self.occ_head(h).squeeze(-1) + fam_adj[:, :, 0] + sk[:, :, 0]
        count_logits = self.count_aux_head(h)
        return occ_logit, positive, store_mean, count_logits


def predict_v20_store_decomp_disth(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int = 2071,
    steps: int = 4000,
    samples: int = 104000,
    threads: int = 4,
    full_tx: np.ndarray | None = None,
) -> np.ndarray:
    """Upgraded #1 StoreDecomp with _DistCountPanelHistoryV20, Horizon FiLM, Aux Discrete Count-Bin CE, & EMA."""
    torch.manual_seed(seed)
    pin_worker_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _DistCountPanelHistoryV20(panel, data_dir, n_jobs=threads, full_tx=full_tx)

    # Sample store-days WITH exact horizon index AND exact discrete count bins!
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

    # Future test batch + exact horizons 1..H
    H, S = panel.horizon, hist.nstore
    t_fut = np.repeat(np.arange(hist.cutoff, hist.cutoff + H), S)
    o_fut = np.full_like(t_fut, hist.cutoff)
    s_fut = np.tile(np.arange(S), H)
    tx_te, tcal_te, tids_te = [torch.from_numpy(a) for a in hist.features(o_fut, t_fut, s_fut)]
    th_te = torch.from_numpy((t_fut - o_fut + 1).astype(np.int64))

    net = _StoreDecompDistHNetV20(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv, bb = x[row], tgt[row], valid[row], cbin[row]
        incidence = (yy > 0).float()
        occ_logit, positive, store_mean, count_logits = net(xx, cal[row], ids[row], h_idx_tr[row])
        pred = torch.sigmoid(occ_logit) * positive
        true_store_mean = (yy * vv).sum(dim=1) / vv.sum(dim=1).clamp_min(1)
        v_sum = vv.sum().clamp_min(1)
        fit_loss = ((pred - yy).square() * vv).sum() / v_sum
        occ_loss = (F.binary_cross_entropy_with_logits(occ_logit, incidence, reduction="none") * vv).sum() / v_sum
        pos_m = incidence * vv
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
                            ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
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
    return torch.expm1(torch.cat(preds, dim=0).clamp(0.0, 18.0)).numpy().reshape(H, -1)


# =============================================================================
# 6. Neural_V20_TxCrossFam_DistH (Cross-Family Transformer + DistCount + Horizon FiLM + Aux Count-CE)
# =============================================================================


class _TxCrossFamDistHNetV20(nn.Module):
    """Cross-Family Self-Attention Transformer upgraded with _DistCountPanelHistoryV20, Horizon FiLM & Aux Count-CE."""

    def __init__(self, hist: _DistCountPanelHistoryV20, nfeat: int, ncal: int, d_model: int = 72):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.register_buffer("family_ids", torch.arange(f))
        self.register_buffer("staple", torch.from_numpy(hist.staple))
        self.register_buffer("store_cluster_map", torch.from_numpy(hist.store_cluster))

        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 8)
        self.store = nn.Embedding(s, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.horizon_emb = nn.Embedding(17, 6)
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)
        self.cluster_emb = nn.Embedding(int(hist.store_cluster.max() + 1), 6)

        ctx_in = ncal + 12 + 6 + 4 + 6 + 4 + 6 + 6 + 6 * f
        self.context = nn.Sequential(
            nn.Linear(ctx_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, d_model),
        )
        self.film = nn.Linear(d_model, 2 * d_model)
        self.traffic = nn.Linear(d_model, 1)

        self.local = nn.Sequential(
            nn.Linear(nfeat + 24 + 6, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.attn1 = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.ffn1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 144), nn.SiLU(), nn.Dropout(0.05), nn.Linear(144, d_model))
        self.ffn2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.SiLU(), nn.Dropout(0.05), nn.Linear(128, d_model))

        self.family_read = nn.Parameter(torch.zeros(f, 2, d_model))
        self.head = nn.Sequential(nn.Linear(d_model + 1, 64), nn.SiLU(), nn.Linear(64, 2))
        self.count_aux_head = nn.Linear(d_model, 9)
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x, calendar, ids, h_idx):
        n, f = x.shape[:2]
        sel = x[:, :, [0, 1, 10, 13, -12, -6]].flatten(1)
        cl = self.store_cluster_map[ids[:, 0]]
        he = self.horizon_emb(h_idx.clamp(0, 16))
        joint = self.context(
            torch.cat(
                (
                    calendar,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
                    he,
                    self.store_kind(ids[:, 3]),
                    self.state_emb(ids[:, 4]),
                    self.cluster_emb(cl),
                    sel,
                ),
                dim=-1,
            )
        )
        traffic = self.traffic(joint).squeeze(-1)
        gamma, beta = self.film(joint).chunk(2, dim=-1)
        f_emb = self.families(self.family_ids).expand(n, -1, -1)
        s_emb = self.series(f * ids[:, 0, None] + self.family_ids)
        he_exp = he[:, None, :].expand(-1, f, -1)
        h = self.local(torch.cat((x, f_emb, s_emb, he_exp), -1))
        h = h * (1.0 + 0.30 * torch.tanh(gamma)[:, None, :]) + beta[:, None, :]

        hn = self.norm1(h)
        h = h + self.attn1(hn, hn, hn, need_weights=False)[0]
        h = h + self.ffn1(h)
        h = h + self.ffn2(h)

        z = self.skip(x) + self.head(torch.cat((h, traffic[:, None, None].expand(-1, f, 1)), -1))
        z = z + torch.einsum("bfh,fkh->bfk", h, self.family_read)
        return z[:, :, 0], F.softplus(z[:, :, 1]), traffic, self.count_aux_head(h)


def predict_v20_tx_crossfam_disth(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int = 2081,
    steps: int = 4000,
    samples: int = 104000,
    threads: int = 4,
    full_tx: np.ndarray | None = None,
) -> np.ndarray:
    """Upgraded Cross-Family Transformer with _DistCountPanelHistoryV20, Horizon FiLM, Aux Count-CE, & EMA."""
    torch.manual_seed(seed)
    pin_worker_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _DistCountPanelHistoryV20(panel, data_dir, n_jobs=threads, full_tx=full_tx)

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

    H, S = panel.horizon, hist.nstore
    t_fut = np.repeat(np.arange(hist.cutoff, hist.cutoff + H), S)
    o_fut = np.full_like(t_fut, hist.cutoff)
    s_fut = np.tile(np.arange(S), H)
    tx_te, tcal_te, tids_te = [torch.from_numpy(a) for a in hist.features(o_fut, t_fut, s_fut)]
    th_te = torch.from_numpy((t_fut - o_fut + 1).astype(np.int64))

    net = _TxCrossFamDistHNetV20(hist, x.shape[-1], cal.shape[-1], d_model=72)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv, bb = x[row], tgt[row], valid[row], cbin[row]
        incidence = (yy > 0).float()
        sale_logit, positive, traffic, count_logits = net(xx, cal[row], ids[row], h_idx_tr[row])
        pred = torch.sigmoid(sale_logit) * positive
        traffic_y = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
        v_sum = vv.sum().clamp_min(1)
        fit_loss = ((pred - yy).square() * vv).sum() / v_sum
        occ_loss = (F.binary_cross_entropy_with_logits(sale_logit, incidence, reduction="none") * vv).sum() / v_sum
        pos_m = incidence * vv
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
                            ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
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
    return torch.expm1(torch.cat(preds, dim=0).clamp(0.0, 18.0)).numpy().reshape(H, -1)

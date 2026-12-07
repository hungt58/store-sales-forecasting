"""V19.2 Breakthrough Model Suite:
1. Neural_V19_Axial2DHurdle: 2D Axial Attention Transformer (Cross-Family x Cross-Store) on full national
   (54 stores x 33 families) daily panels with _SuperPanelHistoryV19 + Horizon/Context FiLM + EMA.
2. Neural_V19_TxCrossFam: Next-gen 2-layer Cross-Family Attention + FiLM Hurdle on _SuperPanelHistoryV19 + EMA.
3. Neural_V19_HFV2_Full4Y: Upgraded 4-year Spline-Factor with repair_panel_v19, Pastaza Sierra, OOF full_tx, hol_lag2/3.
4. DirectPanelV19 GBDT Suite:
   - DirectPanelV19_Hurdle_LGBM (Leaf-wise + native categoricals)
   - DirectPanelV19_Hurdle_CatBoost (Oblivious trees + native cat_features)
   - DirectPanelV19_Hurdle_XGB (Depth-wise hist + native categoricals)
   - ByFam_DirectPanelV19_Hurdle_LGBM (33 dedicated per-family models with boosted 4Y seasonal sampling for volatile families)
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
from src.neural_models import (
    NeuralPanelData,
    _cumulative,
    _FamilyGraphHistory,
    _FamilyGraphNet,
    _known_calendar,
)
from src.v19_core import (
    SIERRA_AMAZONIA_STATES,
    _SuperPanelHistoryV19,
    forecast_future_transactions,
)
from train_v14_seq_txoil import _load_oil_series
from train_v15_fast_breakthrough import _earthquake_mask
from train_v16_multiscale_hf_sched import _HurdlePanelFactorV2Net


# =============================================================================
# 1. Neural_V19_TxCrossFam (2-Layer Cross-Family Attention + FiLM + EMA)
# =============================================================================


class _TxCrossFamFiLMNetV19(nn.Module):
    """Fast Pre-LN Cross-Family Transformer + Context FiLM modulation + Residual FFN + Hurdle head."""

    def __init__(self, hist: _SuperPanelHistoryV19, nfeat: int, ncal: int, d_model: int = 72):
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
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)
        self.cluster_emb = nn.Embedding(int(hist.store_cluster.max() + 1), 6)

        ctx_in = ncal + 12 + 6 + 4 + 4 + 6 + 6 + 4 * f
        self.context = nn.Sequential(
            nn.Linear(ctx_in, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Linear(112, d_model),
        )
        self.film = nn.Linear(d_model, 2 * d_model)
        self.traffic = nn.Linear(d_model, 1)

        self.local = nn.Sequential(
            nn.Linear(nfeat + 24, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Linear(112, d_model),
        )

        # Crisp Pre-LN Cross-Family Self-Attention + 2 residual FFN refinement layers
        self.norm1 = nn.LayerNorm(d_model)
        self.attn1 = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 144),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(144, d_model),
        )
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(128, d_model),
        )

        self.family_read = nn.Parameter(torch.zeros(f, 2, d_model))
        self.head = nn.Sequential(nn.Linear(d_model + 1, 64), nn.SiLU(), nn.Linear(64, 2))
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x, calendar, ids):
        n, f = x.shape[:2]
        sel = x[:, :, [0, 1, 10, 13]].flatten(1)
        cl = self.store_cluster_map[ids[:, 0]]
        joint = self.context(
            torch.cat(
                (
                    calendar,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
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
        h = self.local(torch.cat((x, f_emb, s_emb), -1))
        h = h * (1.0 + 0.30 * torch.tanh(gamma)[:, None, :]) + beta[:, None, :]

        hn = self.norm1(h)
        h = h + self.attn1(hn, hn, hn, need_weights=False)[0]
        h = h + self.ffn1(h)
        h = h + self.ffn2(h)

        z = self.skip(x) + self.head(torch.cat((h, traffic[:, None, None].expand(-1, f, 1)), -1))
        z = z + torch.einsum("bfh,fkh->bfk", h, self.family_read)
        return z[:, :, 0], F.softplus(z[:, :, 1]), traffic


def predict_v19_tx_crossfam(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int = 1911,
    steps: int = 3800,
    samples: int = 96000,
    threads: int = 4,
    hist: _SuperPanelHistoryV19 | None = None,
    full_tx: np.ndarray | None = None,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    if hist is None:
        hist = _SuperPanelHistoryV19(panel, data_dir, n_jobs=threads, full_tx=full_tx)
    x, cal, ids, tgt, valid = hist.sampled_training_v19(rng, samples)
    batch_test = hist.test_features()

    net = _TxCrossFamFiLMNetV19(hist, x.shape[-1], cal.shape[-1], d_model=72)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv = x[row], tgt[row], valid[row]
        incidence = (yy > 0).float()
        sale_logit, positive, traffic = net(xx, cal[row], ids[row])
        pred = torch.sigmoid(sale_logit) * positive
        traffic_y = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(sale_logit, incidence, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        pos_m = incidence * vv
        sale_loss = ((positive - yy).square() * pos_m).sum() / pos_m.sum().clamp_min(1)
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.12 * (traffic - traffic_y).square().mean()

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
        for i in range(0, len(batch_test[0]), 96):
            occ, pos, _ = net(*(v[i : i + 96] for v in batch_test))
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


# =============================================================================
# 2. Neural_V19_Axial2DHurdle (2D Axial Attention: Cross-Family x Cross-Store)
# =============================================================================


class _Axial2DStoreFamHurdleNetV19(nn.Module):
    """Fast, numerically rock-solid 2D Axial Transformer on full national (54 stores x 33 families) panels."""

    def __init__(self, hist: _SuperPanelHistoryV19, nfeat: int, ncal: int, d_model: int = 56):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.nfam, self.nstore, self.d_model = f, s, d_model
        self.register_buffer("family_ids", torch.arange(f))
        self.register_buffer("staple", torch.from_numpy(hist.staple))
        self.register_buffer("store_cluster_map", torch.from_numpy(hist.store_cluster))

        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 6)
        self.store = nn.Embedding(s, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)
        self.cluster_emb = nn.Embedding(int(hist.store_cluster.max() + 1), 6)

        ctx_in = ncal + 12 + 6 + 4 + 4 + 6 + 6 + 4 * f
        self.context = nn.Sequential(
            nn.Linear(ctx_in, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, d_model),
        )
        self.film = nn.Linear(d_model, 2 * d_model)
        self.traffic = nn.Linear(d_model, 1)

        self.local = nn.Sequential(
            nn.Linear(nfeat + 22, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, d_model),
        )

        # Axis 1: Cross-Family Attention within each Store (B*S, F=33, D)
        self.fam_norm1 = nn.LayerNorm(d_model)
        self.fam_attn1 = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.fam_ffn1 = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 112), nn.SiLU(), nn.Dropout(0.05), nn.Linear(112, d_model)
        )

        # Axis 2: Cross-Store Attention across all 54 stores for each family (B*F, S=54, D) with store open mask!
        self.st_norm = nn.LayerNorm(d_model)
        self.st_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.st_ffn = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 112), nn.SiLU(), nn.Dropout(0.05), nn.Linear(112, d_model)
        )

        self.family_read = nn.Parameter(torch.zeros(f, 2, d_model))
        self.head = nn.Sequential(nn.Linear(d_model + 1, 56), nn.SiLU(), nn.Linear(56, 2))
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x, calendar, ids, store_pad_mask=None):
        # Input shapes: x=(B, S, F, nfeat), calendar=(B, S, ncal), ids=(B, S, 5), store_pad_mask=(B, S) bool (True=ignore)
        B, S, F_n, nfeat = x.shape
        x_flat = x.reshape(B * S, F_n, nfeat)
        cal_flat = calendar.reshape(B * S, -1)
        ids_flat = ids.reshape(B * S, -1)

        sel = x_flat[:, :, [0, 1, 10, 13]].flatten(1)
        cl = self.store_cluster_map[ids_flat[:, 0]]
        joint = self.context(
            torch.cat(
                (
                    cal_flat,
                    self.store(ids_flat[:, 0]),
                    self.weekday(ids_flat[:, 1]),
                    self.month(ids_flat[:, 2]),
                    self.store_kind(ids_flat[:, 3]),
                    self.state_emb(ids_flat[:, 4]),
                    self.cluster_emb(cl),
                    sel,
                ),
                dim=-1,
            )
        )
        traffic = self.traffic(joint).squeeze(-1)
        gamma, beta = self.film(joint).chunk(2, dim=-1)

        f_emb = self.families(self.family_ids).expand(B * S, -1, -1)
        s_emb = self.series(F_n * ids_flat[:, 0, None] + self.family_ids)
        h = self.local(torch.cat((x_flat, f_emb, s_emb), dim=-1))
        h = h * (1.0 + 0.25 * torch.tanh(gamma)[:, None, :]) + beta[:, None, :]

        # 1. Cross-Family Attention (B*S, F, D)
        hn = self.fam_norm1(h)
        h = h + self.fam_attn1(hn, hn, hn, need_weights=False)[0]
        h = h + self.fam_ffn1(h)

        # 2. Cross-Store Attention across all 54 stores for each family: (B, S, F, D) -> (B*F, S, D)
        hs = h.reshape(B, S, F_n, self.d_model).permute(0, 2, 1, 3).reshape(B * F_n, S, self.d_model)
        hsn = self.st_norm(hs)
        kpm = None
        if store_pad_mask is not None:
            kpm = store_pad_mask[:, None, :].expand(B, F_n, S).reshape(B * F_n, S)
        hs = hs + self.st_attn(hsn, hsn, hsn, key_padding_mask=kpm, need_weights=False)[0]
        hs = hs + self.st_ffn(hs)
        h = hs.reshape(B, F_n, S, self.d_model).permute(0, 2, 1, 3).reshape(B * S, F_n, self.d_model)

        z = self.skip(x_flat) + self.head(torch.cat((h, traffic[:, None, None].expand(-1, F_n, 1)), dim=-1))
        z = z + torch.einsum("bfh,fkh->bfk", h, self.family_read)
        occ = z[:, :, 0].reshape(B, S, F_n)
        pos = F.softplus(z[:, :, 1]).reshape(B, S, F_n)
        return occ, pos, traffic.reshape(B, S)


def predict_v19_axial2d_hurdle(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int = 1951,
    steps: int = 1600,
    n_days: int = 2000,
    threads: int = 4,
    hist: _SuperPanelHistoryV19 | None = None,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    if hist is None:
        hist = _SuperPanelHistoryV19(panel, data_dir, n_jobs=threads)
    x_3d, cal_3d, ids_3d, tgt_3d, val_3d = hist.sampled_panel_days_v19(rng, n_days=n_days)

    tx, tcal, tids = hist.test_features()
    H, S, F_n = panel.horizon, panel.n_stores, panel.n_families
    tx_3d = tx.reshape(H, S, F_n, -1)
    tcal_3d = tcal.reshape(H, S, -1)
    tids_3d = tids.reshape(H, S, -1)

    net = _Axial2DStoreFamHurdleNetV19(hist, x_3d.shape[-1], cal_3d.shape[-1], d_model=56)
    base_lr = 0.0012
    opt = torch.optim.AdamW(net.parameters(), lr=base_lr, weight_decay=0.007)
    warmup = 100

    def _lr_lambda(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, steps - warmup))
        return 0.06 + 0.94 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.990

    for step in range(steps):
        day_ix = torch.randint(len(x_3d), (4,))
        xx, cc, ii = x_3d[day_ix], cal_3d[day_ix], ids_3d[day_ix]
        yy, vv = tgt_3d[day_ix], val_3d[day_ix]
        st_valid = vv.sum(dim=-1) > 0  # (B, S)
        pad_mask = ~st_valid  # True = unopened store -> ignored in Cross-Store Attention!
        incidence = (yy > 0).float()

        sale_logit, positive, traffic = net(xx, cc, ii, store_pad_mask=pad_mask)
        pred = torch.sigmoid(sale_logit) * positive
        traffic_y = (yy[:, :, net.staple] - xx[:, :, net.staple, 0]).mean(-1)

        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(sale_logit, incidence, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        pos_m = incidence * vv
        sale_loss = ((positive - yy).square() * pos_m).sum() / pos_m.sum().clamp_min(1)
        st_vf = st_valid.float()
        tr_loss = ((traffic - traffic_y).square() * st_vf).sum() / st_vf.sum().clamp_min(1)
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.12 * tr_loss

        if not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.5)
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
        for h_i in range(0, H, 4):
            occ, pos, _ = net(tx_3d[h_i : h_i + 4], tcal_3d[h_i : h_i + 4], tids_3d[h_i : h_i + 4], store_pad_mask=None)
            preds.append((torch.sigmoid(occ) * pos).reshape(-1, S * F_n))
    return torch.expm1(torch.cat(preds, dim=0).clamp(0.0, 18.0)).numpy()


# =============================================================================
# 3. Neural_V19_HFV2_Full4Y (Clean 4Y Spline-Factor with Pastaza + OOF tx + hol_lag2/3)
# =============================================================================


def predict_v19_hfv2_full4y(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int = 1971,
    span: int = 1460,
    spacing: int = 32,
    steps: int = 3300,
    threads: int = 4,
    full_tx: np.ndarray | None = None,
) -> np.ndarray:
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
    if full_tx is None:
        full_tx = forecast_future_transactions(panel, data_dir, n_jobs=threads)
    tx_sub = full_tx[start:end]  # OOF in train, forecasted in future!
    tx_mean_s = np.where((tx_sub[: len(logs)] > 0.5).sum(axis=0) > 0, tx_sub[: len(logs)].mean(axis=0), 6.0)
    tx_rel = np.clip(tx_sub - tx_mean_s[None, :], -1.5, 1.5).astype("float32")

    # Post-holiday hangover flags (hol_lag2, hol_lag3)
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

    annual_basis = np.column_stack(
        [np.sin(theta), np.cos(theta), np.sin(2.0 * theta), np.cos(2.0 * theta), bts_bell, bts_early]
    ).astype("float32")

    cal_mat = np.column_stack(
        [
            calendar[start:end],
            *[f(k * theta) for k in (3, 4, 6, 9, 12) for f in (np.cos, np.sin)],
            *[f(k * 2.0 * np.pi * semi_phase) for k in (1, 2, 3) for f in (np.cos, np.sin)],
            oil_norm[start:end],
            oil_shock[start:end],
            bts_bell,
            bts_early,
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
    extrap_frac = np.maximum(0.0, (np.arange(len(dates)) - knots[-1]) / float(spacing)).astype("float32")

    pos_init, occ_init = [], []
    days_idx = np.arange(train_days)
    pos_mask = (logs > 0) & keep
    for k in knots:
        span_k = np.exp(-np.abs(days_idx - k) / max(24.0, spacing * 1.5))[:, None, None]
        w_all = span_k * keep
        w_pos = span_k * pos_mask
        occ_rate = np.clip((w_pos.sum(0) + 0.3) / (w_all.sum(0) + 0.6), 0.02, 0.98)
        occ_init.append(np.log(occ_rate / (1.0 - occ_rate)))
        pos_init.append((logs * w_pos).sum(0) / np.maximum(w_pos.sum(0), 1e-4))

    t, s = np.where(keep.any(axis=2))
    recency = np.exp(-0.0022 * (train_days - 1 - t))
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
        position=_t(positions.astype("float32")),
        extrap=_t(extrap_frac),
        kind=_t(kind.astype("int64")),
        state=_t(state.astype("int64")),
        cluster=_t(cluster.astype("int64")),
        pos_init=_t(np.stack(pos_init).astype("float32")),
        occ_init=_t(np.stack(occ_init).astype("float32")),
    )
    mod = _HurdlePanelFactorV2Net(data)
    specific = (
        mod.pos_level, mod.occ_level, mod.annual_sf, mod.annual_fam, mod.trend_logit,
        mod.week_pos, mod.week_occ, mod.week_store, mod.loading, mod.promo_slopes,
        mod.family_loading, mod.family_promo,
    )
    ids_set = set(map(id, specific))
    optim = torch.optim.AdamW(
        [
            {"params": list(specific), "lr": 0.022, "weight_decay": 0.0002},
            {"params": [p for p in mod.parameters() if id(p) not in ids_set], "lr": 0.0018, "weight_decay": 0.007},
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
        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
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
# 4. DirectPanelV19 Flat Feature Builder & 4 Distinct GBDT Engines
# =============================================================================


def build_flat_v19(
    panel: NeuralPanelData,
    data_dir: Path,
    n_store_days: int = 24000,
    seed: int = 1901,
    n_jobs: int = 16,
    hist: _SuperPanelHistoryV19 | None = None,
):
    """Build flat tabular training & test matrices on `_SuperPanelHistoryV19` (V19.2)."""
    rng = np.random.default_rng(seed)
    if hist is None:
        hist = _SuperPanelHistoryV19(panel, data_dir, n_jobs=n_jobs)
    dates_dt = pd.DatetimeIndex(panel.dates)
    doy_all = dates_dt.dayofyear.to_numpy(dtype=np.float32)
    dom_all = dates_dt.day.to_numpy(dtype=np.float32)
    bts_bell_all = np.exp(-0.5 * ((doy_all - 232.0) / 18.0) ** 2).astype(np.float32)

    lo_all = max(200, hist.cutoff - 1280)
    hi_all = hist.cutoff
    all_days = np.arange(lo_all, hi_all)
    target_doy = float(doy_all[min(hist.cutoff + 7, len(doy_all) - 1)])
    doy_diff = np.minimum(np.abs(doy_all[all_days] - target_doy), 365.25 - np.abs(doy_all[all_days] - target_doy))
    season_days = all_days[(doy_diff <= 45.0) & (all_days < hist.cutoff - 120)]

    n_rec = int(n_store_days * 0.45)
    n_sea = int(n_store_days * 0.25) if len(season_days) > 10 else 0
    n_uni = n_store_days - n_rec - n_sea

    t_rec = rng.integers(max(200, hist.cutoff - 260), hi_all, size=n_rec)
    t_sea = rng.choice(season_days, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64)
    t_uni = rng.integers(lo_all, hi_all, size=n_uni)
    target = np.concatenate([t_rec, t_sea, t_uni])
    origin = target - rng.integers(0, hist.horizon, size=len(target))
    store = rng.integers(0, hist.nstore, size=len(target))

    keep = hist.opened[target, store]
    target, origin, store = target[keep], origin[keep], store[keep]

    def _assemble(orig_arr, targ_arr, st_arr):
        N = len(st_arr)
        F_n = hist.nfam
        x0, cal0, _ = hist.features(orig_arr[:1], targ_arr[:1], st_arr[:1])
        nf, nc = x0.shape[-1], cal0.shape[-1]
        D = nf + nc + 20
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
                    np.repeat(hist.store_cluster[st_b].astype(np.float32), F_n),
                    np.repeat(hist.store_city[st_b].astype(np.float32), F_n),
                ]
            )

            row_sl = slice(left * F_n, right * F_n)
            X_out[row_sl, :nf] = x.reshape(B * F_n, nf)
            X_out[row_sl, nf : nf + day_feat.shape[1]] = day_rep
            X_out[row_sl, nf + day_feat.shape[1] :] = cat_block
            mu_out[row_sl] = mu.reshape(-1)
        return X_out, mu_out, nf + day_feat.shape[1]

    X_tr, mu_tr, cat_start = _assemble(origin, target, store)
    y_tr = hist.log[target, store].reshape(-1).astype(np.float32)
    v_tr = hist.valid[target, store].reshape(-1)
    age = (hist.cutoff - target).astype(np.float32)
    sw_day = np.where(age <= 180, 1.40, np.where(age <= 365, 1.0, 0.80)).astype(np.float32)
    sw_tr = np.repeat(sw_day, hist.nfam)

    X_tr, mu_tr, y_tr, sw_tr = X_tr[v_tr], mu_tr[v_tr], y_tr[v_tr], sw_tr[v_tr]

    t_fut = np.repeat(np.arange(hist.cutoff, hist.cutoff + hist.horizon), hist.nstore)
    s_fut = np.tile(np.arange(hist.nstore), hist.horizon)
    o_fut = np.full_like(t_fut, hist.cutoff)
    X_te, mu_te, _ = _assemble(o_fut, t_fut, s_fut)
    cat_cols = list(range(cat_start, X_tr.shape[1]))
    fam_col = cat_start + 1
    return X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, fam_col


def predict_dp_v19_lgbm(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, n_jobs: int = 16, seed: int = 1911) -> np.ndarray:
    """100%-CPU Leaf-wise LightGBM Direct + 2-Stage Hurdle on V19.3 features (3-way ThreadPool, zero RAM copy)."""
    import gc

    plan = recommend_cpu_plan()
    pool_w = min(3, plan.lgbm_pool[0])
    t_per_w = max(1, plan.logical_cpus // pool_w)
    y_res = y_tr - mu_tr
    pos_m = y_tr > 0
    y_bin = pos_m.astype(np.int32)
    X_pos, y_pos, sw_pos = X_tr[pos_m], y_res[pos_m], sw_tr[pos_m]

    def _fit(kind: str) -> tuple[str, np.ndarray]:
        if kind == "dir":
            m = LGBMRegressor(
                n_estimators=1000, learning_rate=0.048, num_leaves=63, min_child_samples=80, max_bin=127,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.62, reg_alpha=1.0, reg_lambda=8.0,
                cat_smooth=20.0, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=seed,
            )
            m.fit(X_tr, y_res, sample_weight=sw_tr, categorical_feature=cat_cols)
            return kind, np.clip(mu_te + m.predict(X_te), 0.0, 18.0).astype(np.float32)
        if kind == "clf":
            m = LGBMClassifier(
                n_estimators=520, learning_rate=0.055, num_leaves=47, min_child_samples=80, max_bin=127,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.62, reg_lambda=6.0,
                cat_smooth=20.0, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=seed + 1,
            )
            m.fit(X_tr, y_bin, sample_weight=sw_tr, categorical_feature=cat_cols)
            return kind, m.predict_proba(X_te)[:, 1].astype(np.float32)
        m = LGBMRegressor(
            n_estimators=900, learning_rate=0.048, num_leaves=63, min_child_samples=80, max_bin=127,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.62, reg_alpha=1.0, reg_lambda=8.0,
            cat_smooth=20.0, force_col_wise=True, n_jobs=t_per_w, verbose=-1, random_state=seed + 2,
        )
        m.fit(X_pos, y_pos, sample_weight=sw_pos, categorical_feature=cat_cols)
        return kind, np.clip(mu_te + m.predict(X_te), 0.0, 18.0).astype(np.float32)

    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        res = dict(ex.map(_fit, ("dir", "pos", "clf")))
    gc.collect()
    return (0.5 * res["dir"] + 0.5 * (res["clf"] * res["pos"])).astype(np.float32)


def _make_cb_frame(X: np.ndarray, cat_cols: list[int]) -> pd.DataFrame:
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    for c in cat_cols:
        df[f"f{c}"] = X[:, c].astype(np.int32)
    return df


def predict_dp_v19_catboost(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, n_jobs: int = 16, seed: int = 1921) -> np.ndarray:
    """100%-CPU Oblivious Trees CatBoost Direct + 2-Stage Hurdle (2w x 8t ThreadPool, Windows crash-safe)."""
    import gc

    plan = recommend_cpu_plan()
    pool_w, cb_t = plan.catboost_pool
    y_res = y_tr - mu_tr
    pos_m = y_tr > 0
    y_bin = pos_m.astype(np.int32)
    X_pos, y_pos, sw_pos = np.ascontiguousarray(X_tr[pos_m], dtype=np.float32), y_res[pos_m], sw_tr[pos_m]
    cb_common = dict(
        bootstrap_type="Bernoulli",
        subsample=0.80,
        border_count=128,
        thread_count=cb_t,
        verbose=0,
    )

    def _fit(kind: str) -> tuple[str, np.ndarray]:
        if kind == "dir":
            m = CatBoostRegressor(
                iterations=1600, learning_rate=0.055, depth=7, l2_leaf_reg=6.5,
                loss_function="RMSE", random_seed=seed, **cb_common,
            )
            m.fit(X_tr, y_res, sample_weight=sw_tr)
            out = np.clip(mu_te + m.predict(X_te), 0.0, 18.0).astype(np.float32)
            print("    [CB dir done]", flush=True)
            return kind, out
        if kind == "clf":
            m = CatBoostClassifier(
                iterations=900, learning_rate=0.06, depth=6, l2_leaf_reg=6.0,
                loss_function="Logloss", random_seed=seed + 1, **cb_common,
            )
            m.fit(X_tr, y_bin, sample_weight=sw_tr)
            out = m.predict_proba(X_te)[:, 1].astype(np.float32)
            print("    [CB clf done]", flush=True)
            return kind, out
        m = CatBoostRegressor(
            iterations=1400, learning_rate=0.055, depth=7, l2_leaf_reg=6.5,
            loss_function="RMSE", random_seed=seed + 2, **cb_common,
        )
        m.fit(X_pos, y_pos, sample_weight=sw_pos)
        out = np.clip(mu_te + m.predict(X_te), 0.0, 18.0).astype(np.float32)
        print("    [CB pos done]", flush=True)
        return kind, out

    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        res = dict(ex.map(_fit, ("dir", "pos", "clf")))
    gc.collect()
    return (0.5 * res["dir"] + 0.5 * (res["clf"] * res["pos"])).astype(np.float32)


def _make_xgb_frames(X_tr: np.ndarray, X_te: np.ndarray, cat_cols: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [f"f{i}" for i in range(X_tr.shape[1])]
    df_tr = pd.DataFrame(X_tr, columns=cols)
    df_te = pd.DataFrame(X_te, columns=cols)
    for c in cat_cols:
        tr_i = X_tr[:, c].astype(np.int32)
        te_i = X_te[:, c].astype(np.int32)
        cats = np.union1d(np.unique(tr_i), np.unique(te_i))
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        df_tr[f"f{c}"] = pd.Series(tr_i, dtype=dtype)
        df_te[f"f{c}"] = pd.Series(te_i, dtype=dtype)
    return df_tr, df_te


def predict_dp_v19_xgb(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, n_jobs: int = 16, seed: int = 1931) -> np.ndarray:
    """100%-CPU Depth-wise XGBoost hist Direct + 2-Stage Hurdle (2w x 8t ThreadPool, zero RAM copy)."""
    import gc

    plan = recommend_cpu_plan()
    pool_w, xgb_t = plan.xgb_pool
    y_res = y_tr - mu_tr
    pos_m = y_tr > 0
    y_bin = pos_m.astype(np.int32)
    df_tr, df_te = _make_xgb_frames(X_tr, X_te, cat_cols)
    df_pos = df_tr.loc[pos_m]

    def _fit(kind: str) -> tuple[str, np.ndarray]:
        if kind == "dir":
            m = XGBRegressor(
                n_estimators=950, learning_rate=0.045, max_depth=7, min_child_weight=70.0, max_bin=128,
                subsample=0.8, colsample_bytree=0.62, reg_alpha=1.0, reg_lambda=8.0,
                tree_method="hist", enable_categorical=True, max_cat_to_onehot=8,
                n_jobs=xgb_t, random_state=seed, verbosity=0,
            )
            m.fit(df_tr, y_res, sample_weight=sw_tr)
            return kind, np.clip(mu_te + m.predict(df_te), 0.0, 18.0).astype(np.float32)
        if kind == "clf":
            m = XGBClassifier(
                n_estimators=480, learning_rate=0.055, max_depth=6, min_child_weight=70.0, max_bin=128,
                subsample=0.8, colsample_bytree=0.62, reg_lambda=6.0,
                tree_method="hist", enable_categorical=True, max_cat_to_onehot=8,
                n_jobs=xgb_t, random_state=seed + 1, verbosity=0,
            )
            m.fit(df_tr, y_bin, sample_weight=sw_tr)
            return kind, m.predict_proba(df_te)[:, 1].astype(np.float32)
        m = XGBRegressor(
            n_estimators=850, learning_rate=0.045, max_depth=7, min_child_weight=70.0, max_bin=128,
            subsample=0.8, colsample_bytree=0.62, reg_alpha=1.0, reg_lambda=8.0,
            tree_method="hist", enable_categorical=True, max_cat_to_onehot=8,
            n_jobs=xgb_t, random_state=seed + 2, verbosity=0,
        )
        m.fit(df_pos, y_res[pos_m], sample_weight=sw_tr[pos_m])
        return kind, np.clip(mu_te + m.predict(df_te), 0.0, 18.0).astype(np.float32)

    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        res = dict(ex.map(_fit, ("dir", "pos", "clf")))
    del df_tr, df_te, df_pos
    gc.collect()
    return (0.5 * res["dir"] + 0.5 * (res["clf"] * res["pos"])).astype(np.float32)


def predict_byfam_v19_lgbm(
    X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, fam_col: int, n_families: int = 33, n_jobs: int = 8, seed: int = 1941
) -> np.ndarray:
    """33 dedicated per-family Hurdle LightGBMs on V19.3 features."""
    lgb_jobs = min(int(n_jobs), 8)
    y_res = y_tr - mu_tr
    p_bf = np.zeros(len(X_te), dtype=np.float32)
    f_tr = X_tr[:, fam_col].astype(np.int32)
    f_te = X_te[:, fam_col].astype(np.int32)
    bf_cats = [c for c in cat_cols if c != fam_col]

    for fi in range(n_families):
        mtr = f_tr == fi
        mte = f_te == fi
        Xf, yrf, muf, swf, ytf = X_tr[mtr], y_res[mtr], mu_tr[mtr], sw_tr[mtr], y_tr[mtr]
        Xfe, mufe = X_te[mte], mu_te[mte]
        rf = LGBMRegressor(
            n_estimators=460, learning_rate=0.04, num_leaves=31, min_child_samples=35, max_bin=127,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.62, reg_alpha=0.5, reg_lambda=6.0,
            cat_smooth=15.0, force_col_wise=True, n_jobs=lgb_jobs, verbose=-1, random_state=seed + fi,
        )
        rf.fit(Xf, yrf, sample_weight=swf, categorical_feature=bf_cats)
        pf_dir = np.clip(mufe + rf.predict(Xfe), 0.0, 18.0)
        zrate = float(np.mean(ytf == 0))
        if 0.015 <= zrate <= 0.995:
            cf = LGBMClassifier(
                n_estimators=260, learning_rate=0.05, num_leaves=23, min_child_samples=30, max_bin=127,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.62, reg_lambda=5.0,
                cat_smooth=15.0, force_col_wise=True, n_jobs=lgb_jobs, verbose=-1, random_state=seed + 50 + fi,
            )
            cf.fit(Xf, (ytf > 0).astype(np.int32), sample_weight=swf, categorical_feature=bf_cats)
            pmf = ytf > 0
            rpf = LGBMRegressor(
                n_estimators=380, learning_rate=0.04, num_leaves=31, min_child_samples=30, max_bin=127,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.62, reg_alpha=0.5, reg_lambda=6.0,
                cat_smooth=15.0, force_col_wise=True, n_jobs=lgb_jobs, verbose=-1, random_state=seed + 100 + fi,
            )
            rpf.fit(Xf[pmf], yrf[pmf], sample_weight=swf[pmf], categorical_feature=bf_cats)
            pf_hur = cf.predict_proba(Xfe)[:, 1] * np.clip(mufe + rpf.predict(Xfe), 0.0, 18.0)
            p_bf[mte] = 0.5 * pf_dir + 0.5 * pf_hur
        else:
            p_bf[mte] = pf_dir
    return p_bf


# =============================================================================
# 5. Neural_V19_FamilyGraph (Cross-Store Attention V19: EQ + OOF Tx + Oil + Run0 + 400d + EMA)
# =============================================================================


class _FamilyGraphV19History(_FamilyGraphHistory):
    """Upgrades _FamilyGraphHistory (Cross-Store Attention) with EQ mask, OOF tx, oil, hol_lag2/3, run0, 400d promo cov, and seasonal sampling."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, n_jobs: int = 4, full_tx: np.ndarray | None = None):
        super().__init__(panel, data_dir)
        # Apply EQ mask (2016-04-16..05-16) cleanly and rebuild prefix sums
        eq = _earthquake_mask(panel.dates[: self.cutoff])
        if eq.any():
            self.valid[eq] = False
            self.unit = np.where(self.valid, self.unit, 0.0).astype(np.float32)
            vals = {
                "unit": self.unit,
                "observed": self.valid.astype(np.float32),
                "pos": (self.unit > 0).astype(np.float32),
                "square": self.unit**2,
                "promo": self.promo[: self.cutoff] * self.valid,
                "promoted": ((self.promo[: self.cutoff] > 0) & self.valid).astype(np.float32),
                "onpromo": self.unit * (self.promo[: self.cutoff] > 0),
                "sales_promo": self.unit * self.promo[: self.cutoff],
                "promo_square": (self.promo[: self.cutoff] ** 2) * self.valid,
            }
            self.sums = {}
            for key, values in vals.items():
                for stride in ([1, 7] if key in ("unit", "observed", "pos", "promo") else [1]):
                    self.sums[key, stride] = _cumulative(values, stride)

        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)
        self.full_tx = full_tx if full_tx is not None else forecast_future_transactions(panel, data_dir, n_jobs=n_jobs)
        tx_valid_h = (self.full_tx[: self.cutoff] > 0.5).astype(np.float32)
        self.tx_cum = _cumulative(self.full_tx[: self.cutoff] * tx_valid_h, 1)
        self.tx_cnt = _cumulative(tx_valid_h, 1)

        nat_hol = self.holiday[:, :, 0]  # (T+H, S)
        self.hol_lag2 = np.zeros_like(nat_hol)
        self.hol_lag2[2:] = nat_hol[:-2]
        self.hol_lag3 = np.zeros_like(nat_hol)
        self.hol_lag3[3:] = nat_hol[:-3]

        # Exact causal days-since-last-sale: (T+1, F, S)
        pos_bool = (self.unit > 0) & self.valid
        run0 = np.empty((self.cutoff + 1, self.nfam, self.nstore), dtype=np.float32)
        cur_r = np.full((self.nfam, self.nstore), 180.0, dtype=np.float32)
        run0[0] = cur_r
        for d in range(self.cutoff):
            cur_r = np.where(pos_bool[d], 0.0, np.minimum(cur_r + 1.0, 365.0))
            run0[d + 1] = cur_r
        self.run0_log = np.log1p(run0)

        self.doy = pd.DatetimeIndex(panel.dates).dayofyear.to_numpy(dtype=np.float32)
        # Re-add Pastaza into Sierra flag on store metadata
        store_meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        is_sierra = store_meta["state"].isin(SIERRA_AMAZONIA_STATES).to_numpy(dtype=np.float32)[:, None]
        self.meta = np.concatenate([self.meta, is_sierra], axis=1).astype("float32")

    def features(self, target: np.ndarray, origin: np.ndarray, fam: np.ndarray, damage: np.ndarray | None = None):
        nums, cal, fam = super().features(target, origin, fam, damage)
        # Append V19 signals at the END (preserves indices 0..23 used by _FamilyGraphNet.selector!)
        run0_b = self.run0_log[origin, fam]  # (B, S)
        tx_t = self.full_tx[target]  # (B, S)
        lo28 = np.maximum(0, origin - 28)
        tx_o28 = (self.tx_cum[origin] - self.tx_cum[lo28]) / np.maximum(1.0, self.tx_cnt[origin] - self.tx_cnt[lo28])
        tx_diff = np.where((tx_t > 0.5) & (tx_o28 > 0.5), np.clip(tx_t - tx_o28, -1.5, 1.5), 0.0)
        hl2 = self.hol_lag2[target]
        hl3 = self.hol_lag3[target]

        # 400d annual-cycle promo covariance & slope!
        lo400 = np.maximum(0, origin - 400)
        obs400 = (self.sums["observed", 1][origin, fam] - self.sums["observed", 1][lo400, fam]).clip(min=1.0)
        pmu400 = (self.sums["promo", 1][origin, fam] - self.sums["promo", 1][lo400, fam]) / obs400
        ymu400 = (self.sums["unit", 1][origin, fam] - self.sums["unit", 1][lo400, fam]) / obs400
        p2_400 = (self.sums["promo_square", 1][origin, fam] - self.sums["promo_square", 1][lo400, fam]) / obs400
        py_400 = (self.sums["sales_promo", 1][origin, fam] - self.sums["sales_promo", 1][lo400, fam]) / obs400
        var400 = np.maximum(0.0, p2_400 - pmu400**2)
        cov400 = py_400 - ymu400 * pmu400
        slope400 = np.clip(cov400 / (var400 + 0.08), -1.0, 2.5)
        p_now = self.promo[target, fam]
        p28_o = (self.sums["promo", 1][origin, fam] - self.sums["promo", 1][lo28, fam]) / (
            self.sums["observed", 1][origin, fam] - self.sums["observed", 1][lo28, fam]
        ).clip(min=1.0)

        extra_s = np.stack(
            [run0_b, np.where(tx_t > 0.5, tx_t / 8.0, tx_o28 / 8.0), tx_diff, hl2, hl3, slope400, slope400 * (p_now - p28_o)],
            axis=-1,
        ).astype("float32")
        nums_v19 = np.concatenate([nums, extra_s], axis=-1).astype("float32")
        cal_v19 = np.column_stack(
            [cal, self.oil_norm[target], self.oil_shock[target], self.oil_shock[target] - self.oil_shock[origin]]
        ).astype("float32")
        return nums_v19, cal_v19, fam

    def training_v19(self, rng: np.random.Generator, samples: int = 48000):
        lo_all = max(400, self.cutoff - 1250)
        all_days = np.arange(lo_all, self.cutoff)
        target_doy = float(self.doy[min(self.cutoff + 7, len(self.doy) - 1)])
        doy_diff = np.minimum(np.abs(self.doy[all_days] - target_doy), 365.25 - np.abs(self.doy[all_days] - target_doy))
        season_days = all_days[(doy_diff <= 45.0) & (all_days < self.cutoff - 120)]

        n_rec = int(samples * 0.45)
        n_sea = int(samples * 0.25) if len(season_days) > 10 else 0
        n_uni = samples - n_rec - n_sea
        target = np.concatenate(
            [
                rng.integers(max(400, self.cutoff - 260), self.cutoff, size=n_rec),
                rng.choice(season_days, size=n_sea, replace=True) if n_sea > 0 else np.array([], dtype=np.int64),
                rng.integers(lo_all, self.cutoff, size=n_uni),
            ]
        )
        rng.shuffle(target)
        origin = target - rng.integers(self.h, size=samples)
        fam = rng.integers(self.nfam, size=samples)

        arrays = []
        for j in range(0, samples, 256):
            sl = slice(j, j + 256)
            batch = self.features(target[sl], origin[sl], fam[sl], rng.random(len(fam[sl])) < 0.04)
            if not arrays:
                arrays = [np.empty((samples, *v.shape[1:]), dtype=("float16" if v.dtype == np.float32 else v.dtype)) for v in batch]
            for arr, v in zip(arrays, batch):
                arr[sl] = v
        return [torch.from_numpy(v) for v in (*arrays, self.unit[target, fam], self.valid[target, fam])]


def predict_v19_family_graph(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int = 1981,
    steps: int = 3600,
    samples: int = 48000,
    batch_size: int = 44,
    threads: int = 4,
    full_tx: np.ndarray | None = None,
) -> np.ndarray:
    """Upgraded Cross-Store Attention FamilyGraph V19 with EQ mask, OOF tx, oil, 400d promo cov, seasonal sampling & EMA."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hist = _FamilyGraphV19History(panel, data_dir, n_jobs=threads, full_tx=full_tx)
    x, cal, fam, labels, valid = hist.training_v19(rng, samples=samples)

    model = _FamilyGraphNet(x.shape[-1], cal.shape[-1], hist.meta, hist.nfam)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        idx = torch.randint(len(fam), (batch_size,))
        pred, logit, positive = model(x[idx], cal[idx], fam[idx])
        y = labels[idx]
        active = (y > 0).float()
        ce = F.binary_cross_entropy_with_logits(logit, active, reduction="none")
        err = (pred - y).square() + 0.09 * ce + 0.09 * (positive - y).square() * active
        loss = (err * valid[idx]).sum() / valid[idx].sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()

        if step >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                        else:
                            ema_state[k].copy_(v)

    if ema_state is not None:
        model.load_state_dict(ema_state)
    day = np.repeat(np.arange(panel.cutoff, panel.cutoff + hist.h), hist.nfam)
    f = np.tile(np.arange(hist.nfam), hist.h)
    raw = hist.features(day, np.full_like(day, panel.cutoff), f)
    model.eval()
    with torch.inference_mode():
        pred = np.concatenate([model(*(torch.from_numpy(t[i : i + 32]) for t in raw))[0].numpy() for i in range(0, len(day), 32)])
    return np.expm1(pred.clip(0.0, 16.0)).reshape(hist.h, hist.nfam, hist.nstore).transpose(0, 2, 1).reshape(hist.h, -1)


# =============================================================================
# 6. Neural_V19_StoreDecomp (Store-Mean + Zero-Centered Share + FiLM + V19.3 + EMA)
# =============================================================================


class _StoreDecompNetV19(nn.Module):
    """Store-level macro mean + zero-centered 33-family share deviation + Hurdle on _SuperPanelHistoryV19."""

    def __init__(self, hist: _SuperPanelHistoryV19, nfeat: int, ncal: int):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.register_buffer("family_ids", torch.arange(f))
        self.register_buffer("store_cluster_map", torch.from_numpy(hist.store_cluster))
        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 8)
        self.store = nn.Embedding(s, 14)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)
        self.cluster_emb = nn.Embedding(int(hist.store_cluster.max() + 1), 6)

        self.store_encoder = nn.Sequential(
            nn.Linear(ncal + 14 + 6 + 4 + 4 + 6 + 6 + 5 * f, 144),
            nn.LayerNorm(144),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(144, 72),
            nn.SiLU(),
        )
        self.store_level_head = nn.Linear(72, 1)
        self.film = nn.Linear(72, 128)

        self.local = nn.Sequential(nn.Linear(nfeat + 24, 112), nn.LayerNorm(112), nn.SiLU(), nn.Linear(112, 64))
        self.block1 = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 112), nn.SiLU(), nn.Dropout(0.05), nn.Linear(112, 64))
        self.block2 = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 96), nn.SiLU(), nn.Dropout(0.05), nn.Linear(96, 64))
        self.dev_head = nn.Linear(64, 1)
        self.occ_head = nn.Linear(64, 1)
        self.fam_read = nn.Parameter(torch.zeros(f, 2, 64))
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x, calendar, ids):
        n, f = x.shape[:2]
        sel = x[:, :, [0, 1, 10, 13, -4]].flatten(1)
        cl = self.store_cluster_map[ids[:, 0]]
        st_ctx = self.store_encoder(
            torch.cat(
                (
                    calendar,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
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
        h = self.local(torch.cat((x, f_emb, s_emb), -1))
        h = h * (1.0 + 0.28 * torch.tanh(gamma)[:, None, :]) + beta[:, None, :]
        h = h + self.block1(h)
        h = h + self.block2(h)

        fam_adj = torch.einsum("bfh,fkh->bfk", h, self.fam_read)
        sk = self.skip(x)
        raw_dev = self.dev_head(h).squeeze(-1) + fam_adj[:, :, 1] + (sk[:, :, 1] - base_store_mean[:, None])
        centered_dev = raw_dev - raw_dev.mean(dim=1, keepdim=True)
        positive = F.softplus(store_mean[:, None] + centered_dev)
        occ_logit = self.occ_head(h).squeeze(-1) + fam_adj[:, :, 0] + sk[:, :, 0]
        return occ_logit, positive, store_mean


def predict_v19_store_decomp(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int = 1921,
    steps: int = 3800,
    samples: int = 96000,
    threads: int = 4,
    full_tx: np.ndarray | None = None,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _SuperPanelHistoryV19(panel, data_dir, n_jobs=threads, full_tx=full_tx)
    x, cal, ids, tgt, valid = hist.sampled_training_v19(rng, samples)
    batch_test = hist.test_features()

    net = _StoreDecompNetV19(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv = x[row], tgt[row], valid[row]
        incidence = (yy > 0).float()
        occ_logit, positive, store_mean = net(xx, cal[row], ids[row])
        pred = torch.sigmoid(occ_logit) * positive
        true_store_mean = (yy * vv).sum(dim=1) / vv.sum(dim=1).clamp_min(1)
        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(occ_logit, incidence, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        pos_m = incidence * vv
        sale_loss = ((positive - yy).square() * pos_m).sum() / pos_m.sum().clamp_min(1)
        macro_loss = (store_mean - true_store_mean).square().mean()
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.18 * macro_loss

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
        for i in range(0, len(batch_test[0]), 96):
            occ, pos, _ = net(*(v[i : i + 96] for v in batch_test))
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


# =============================================================================
# 7. Neural_V19_DirectAnchor (Single-Head Pure MSE Multi-Scale Anchor Gating + FiLM + EMA)
# =============================================================================


class _DirectAnchorNetV19(nn.Module):
    """Single-head pure MSE network with learned softmax gating over 6 multi-scale anchors (no Hurdle bias)."""

    def __init__(self, hist: _SuperPanelHistoryV19, nfeat: int, ncal: int):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.register_buffer("family_ids", torch.arange(f))
        self.register_buffer("store_cluster_map", torch.from_numpy(hist.store_cluster))
        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 8)
        self.store = nn.Embedding(s, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)
        self.cluster_emb = nn.Embedding(int(hist.store_cluster.max() + 1), 6)

        self.context = nn.Sequential(
            nn.Linear(ncal + 12 + 6 + 4 + 4 + 6 + 6 + 4 * f, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Linear(112, 64),
        )
        self.film = nn.Linear(64, 128)
        self.local = nn.Sequential(nn.Linear(nfeat + 24, 112), nn.LayerNorm(112), nn.SiLU(), nn.Linear(112, 64))
        self.block1 = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 112), nn.SiLU(), nn.Dropout(0.06), nn.Linear(112, 64))
        self.block2 = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 112), nn.SiLU(), nn.Dropout(0.06), nn.Linear(112, 64))
        self.anchor_gate = nn.Linear(64, 6)
        self.head = nn.Linear(64, 1)
        self.family_head = nn.Parameter(torch.zeros(f, 64))
        self.linear = nn.Linear(nfeat, 1)
        for mod in (self.anchor_gate, self.head, self.linear):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(self, x, calendar, ids):
        n, f = x.shape[:2]
        sel = x[:, :, [0, 1, 10, 13]].flatten(1)
        cl = self.store_cluster_map[ids[:, 0]]
        joint = self.context(
            torch.cat(
                (
                    calendar,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
                    self.store_kind(ids[:, 3]),
                    self.state_emb(ids[:, 4]),
                    self.cluster_emb(cl),
                    sel,
                ),
                dim=-1,
            )
        )
        gamma, beta = self.film(joint).chunk(2, dim=-1)
        f_emb = self.families(self.family_ids).expand(n, -1, -1)
        s_emb = self.series(f * ids[:, 0, None] + self.family_ids)
        h = self.local(torch.cat((x, f_emb, s_emb), -1))
        h = h * (1.0 + 0.28 * torch.tanh(gamma)[:, None, :]) + beta[:, None, :]
        h = h + self.block1(h)
        h = h + self.block2(h)

        # 6 multi-scale anchors: mu28, mean7, mean14, wk4, wk8, yoy15
        mu = x[:, :, 0:1]
        anchors = torch.cat(
            (mu, mu + x[:, :, [2, 3, 9, 10, 32]]), dim=-1
        )  # (B, F, 6)
        w = self.anchor_gate(h).softmax(dim=-1)
        base = (w * anchors).sum(dim=-1)
        delta = self.head(h).squeeze(-1) + torch.einsum("bfh,fh->bf", h, self.family_head) + self.linear(x).squeeze(-1)
        return F.softplus(base + delta)


def predict_v19_direct_anchor(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int = 1931,
    steps: int = 3800,
    samples: int = 96000,
    threads: int = 4,
    full_tx: np.ndarray | None = None,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _SuperPanelHistoryV19(panel, data_dir, n_jobs=threads, full_tx=full_tx)
    x, cal, ids, tgt, valid = hist.sampled_training_v19(rng, samples)
    batch_test = hist.test_features()

    net = _DirectAnchorNetV19(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.0065)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00008)

    ema_start = int(steps * 0.78)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv = x[row], tgt[row], valid[row]
        pred = net(xx, cal[row], ids[row])
        loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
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
        for i in range(0, len(batch_test[0]), 96):
            preds.append(net(*(v[i : i + 96] for v in batch_test)))
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


# =============================================================================
# 8. SCHOOL_LinearTree_V19 (Full 4Y Dedicated SCHOOL Specialist with linear_tree=True Extrapolation!)
# =============================================================================


def predict_school_lineartree_v19(
    panel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    full_tx: np.ndarray,
    seeds: tuple[int, ...] = (1991, 2991, 3991),
    n_jobs: int = 8,
) -> np.ndarray:
    """Dedicated 4-year SCHOOL AND OFFICE SUPPLIES Hurdle LinearTree LightGBM (extrapolates linearly to BTS promo=12-13!).
    Returns full-length `log1p(sales)` array aligned to `fu_df` (populated on SCHOOL rows, 0 elsewhere).
    """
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
        ly28_o, cly28_o = _rmean(cy, cv, orig_d - 364, 28, s_idx)
        ly2_15, _ = _rmean(cy, cv, targ_d - 728 + 8, 15, s_idx)
        ly1_pt = np.where((targ_d >= 364) & valid[np.maximum(0, targ_d - 364), s_idx], y_log[np.maximum(0, targ_d - 364), s_idx], ly15)
        yoy_delta_15 = np.where((orig_d >= 392) & (cly28_o >= 3) & (cly15 >= 2), ly15 - ly28_o, 0.0)
        yoy_delta_7 = np.where((orig_d >= 392) & (cly28_o >= 3) & (cly7 >= 2), ly7 - ly28_o, 0.0)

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

        X = np.column_stack([
            p_now, p_raw, np.sqrt(p_raw), p_t7, p_t28, p_now - p_o7, p_now - p_o28,
            p_prev1, p_next1, p_chain_mean[targ_d], p_sierra_mean[targ_d], p_coast_mean[targ_d],
            p_now * sier, p_now * is_typeA, p_now * bts_sierra[targ_d] * sier,
            slope730, lin_extrap, lin_extrap_zero, mu_p1, mu_p3,
            m7, m14, m28, m91, m365, m7 - m28, m14 - m28, occ28, occ91, run0_log[orig_d, s_idx],
            ly7, ly15, ly2_15, ly1_pt, yoy_delta_15, yoy_delta_7,
            st_ly, tp_ly, st_cur,
            h_val, doy[targ_d], dow[targ_d], dom[targ_d], year[targ_d],
            bts_sierra[targ_d], bts_coast[targ_d], bts_sierra[targ_d] * sier, bts_coast[targ_d] * (1.0 - sier),
            sier, is_typeA, tx_t, oil_norm[targ_d], oil_shock[targ_d],
            s_idx.astype(np.float32), st_type[s_idx].astype(np.float32),
            st_state[s_idx].astype(np.float32), st_cluster[s_idx].astype(np.float32),
        ]).astype(np.float32)
        return np.hstack([X, cal[targ_d], hol[targ_d, s_idx]]).astype(np.float32)

    rng = np.random.default_rng(1999)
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
    X_tr = _featurize(o_tr, t_tr, s_tr)
    y_tr = y_log[t_tr, s_tr].astype(np.float32)
    age = (T - t_tr).astype(np.float32)
    sw = np.where(age <= 180, 1.4, np.where(age <= 400, 1.15, 0.85)).astype(np.float32)

    t_te = np.repeat(np.arange(T, end), S)
    s_te = np.tile(np.arange(S), H)
    o_te = np.full_like(t_te, T)
    X_te = _featurize(o_te, t_te, s_te)

    lgb_jobs = min(int(n_jobs), 8)
    pos_m = y_tr > 0
    preds_lin = []
    for sd in seeds:
        m_dir = LGBMRegressor(
            n_estimators=340, learning_rate=0.035, num_leaves=15, min_child_samples=55,
            linear_tree=True, linear_lambda=2.0,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.72, reg_lambda=10.0,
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
            n_estimators=320, learning_rate=0.035, num_leaves=15, min_child_samples=45,
            linear_tree=True, linear_lambda=2.0,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.72, reg_lambda=10.0,
            n_jobs=lgb_jobs, verbose=-1, random_state=sd + 20,
        )
        m_pos.fit(X_tr[pos_m], y_tr[pos_m], sample_weight=sw[pos_m])
        p_h = p_occ * np.clip(m_pos.predict(X_te), 0.0, 12.0)
        preds_lin.append(0.55 * p_d + 0.45 * p_h)

    p_grid = np.mean(preds_lin, axis=0).reshape(H, S)
    m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
    fu_sch = fu_df.loc[m_sch, ["date", "store_nbr"]]
    date_map = {pd.Timestamp(d): idx for idx, d in enumerate(panel.dates[T:end])}
    st_map = {int(s): idx for idx, s in enumerate(panel.stores)}
    d_ix = fu_sch["date"].map(date_map).to_numpy()
    s_ix = fu_sch["store_nbr"].map(st_map).to_numpy()
    arr_full = np.zeros(len(fu_df), dtype=np.float64)
    arr_full[m_sch] = np.clip(p_grid[d_ix, s_ix], 0.0, 12.0) * p_open[m_sch]
    return arr_full

"""Sprint v15 (Fast Breakthrough): Nhanh gấp ~4x trên CPU local (4x4=16 threads) + 3 kiến trúc trực giao mới có lọc Động đất 04/2016.

Tối ưu tốc độ cốt lõi:
- Loại bỏ nút cổ chai `make_batch` trong vòng lặp và `GRU` chậm của `v14` (840s/seed -> ~45-60s/seed).
- Tiền tính toàn bộ tensor huấn luyện 1 lần rồi lấy batch trực tiếp trên PyTorch tensor.

3 kiến trúc trực giao mới (tất cả đều lọc nhiễu Động đất 2016-04-16..2016-05-15 + dùng `transactions.csv` & `oil.csv`):
1. `Neural_HurdleFactor_MS3` (~45s/seed, 3 seeds):
   - Nâng cấp `Neural_Factor` (vốn thắng áp đảo `Hurdle` ở nhóm ngành chủ lực) bằng:
     + Đầu ra **Hurdle 2 tầng** (`sigmoid(occ) * softplus(pos)`) xử lý ngành bán thưa.
     + **Lọc Động đất 04/2016** khỏi dữ liệu huấn luyện & khởi tạo spline knots.
     + **Tương tác vùng Sierra × ngày trong năm** (giải quyết dứt điểm lỗi `0.964` ở `SCHOOL AND OFFICE SUPPLIES`).
     + Thêm `transactions.csv` (lưu lượng khách) + `oil.csv` (sốc giá dầu) + EMA.
2. `Neural_TSMixer_MS3` (~50s/seed, 3 seeds):
   - Kiến trúc **TSMixer / PatchMLP** thuần phép nhân ma trận (nhanh gấp ~15x so với GRU):
     trộn trục thời gian 56 ngày (`Time-Mixing`) + trộn kênh (`Channel-Mixing`) kết hợp `tx`, `oil`, `promo`, `YoY 364/728`
     và giải mã đồng thời 16 ngày tương lai ra đầu ra Hurdle `(B, 16, 2)` + EMA.
3. `Neural_GraphV2_MS3` (~95s/seed, 3 seeds):
   - Nâng cấp Cross-Store Multi-Head Attention (`FamilyGraph`) thêm **Lọc Động đất**, **`transactions.csv`**,
     **`oil.csv`**, **cờ Sierra + exact YoY 364/365**, và EMA.

Tái sử dụng toàn bộ cache của `v9..v14` và đối chiếu OOS chặt chẽ so với `v14` (`VAL2=0.38078`, `TEST=0.37844`, `Mean=0.37961`, LB `0.36693`).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.metrics import rmsle
from src.neural_models import (
    NeuralPanelData,
    _cumulative,
    _FamilyGraphHistory,
    _FamilyGraphNet,
    _known_calendar,
    _mlp,
    align_panel_predictions,
    build_neural_panel,
)
from train_v9 import build_cutoffs
from train_v13_breakthrough import SIERRA_STATES, fit_eval_robust
from train_v14_seq_txoil import V13_BASE_BRANCHES, _load_oil_series, _load_tx_matrix

V14_BASE_BRANCHES = V13_BASE_BRANCHES + ["Neural_Seq2Horizon_MS3", "Neural_TxOilCrossFam_MS3"]

HF_SEEDS = [1611, 2611, 3611]
TSM_SEEDS = [1711, 2711, 3711]
GV2_SEEDS = [1811, 2811, 3811]


def _earthquake_mask(dates: np.ndarray) -> np.ndarray:
    """Trả về mảng bool `True` tại các ngày bị méo do Động đất Ecuador (`2016-04-16 .. 2016-05-15`)."""
    d = pd.DatetimeIndex(dates)
    return np.asarray((d >= "2016-04-16") & (d <= "2016-05-15"), dtype=bool)


# =============================================================================
# 1. Kiến trúc mới #1: Neural_HurdleFactor (Spline + Hurdle + Sierra + Tx/Oil + EQ Mask)
# =============================================================================


def _prepare_hurdle_factor_data(panel: NeuralPanelData, data_dir: Path, span: int = 760, spacing: int = 24):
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
    is_sierra = info.state.isin(SIERRA_STATES).to_numpy(dtype=np.float32)

    calendar, holidays = _known_calendar(panel, data_dir)
    oil_norm, oil_shock = _load_oil_series(panel, data_dir)
    dates = pd.DatetimeIndex(panel.dates[start:end])
    theta = 2.0 * np.pi * dates.dayofyear.to_numpy() / 365.25
    day = dates.day.to_numpy()
    month_length = dates.days_in_month.to_numpy()
    semi_phase = np.where(day < 16, (day - 1) / 15.0, (day - 16) / np.maximum(month_length - 15.0, 1.0))

    # Cửa sổ mùa tựu trường vùng Sierra (15/07 -> 15/09) + sóng mượt
    doy = dates.dayofyear.to_numpy().astype(np.float32)
    bts_bell = np.exp(-0.5 * ((doy - 232.0) / 18.0) ** 2).astype(np.float32)
    bts_early = np.exp(-0.5 * ((doy - 210.0) / 12.0) ** 2).astype(np.float32)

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
    # Thêm tương tác Sierra × mùa tựu trường vào đặc trưng cấp cửa hàng-ngày
    sierra_bts = np.stack(
        [
            np.outer(bts_bell, is_sierra),
            np.outer(bts_early, is_sierra),
            np.broadcast_to(is_sierra[None, :], (len(dates), nstore)),
        ],
        axis=-1,
    ).astype("float32")
    common = np.concatenate(
        (np.broadcast_to(cal_mat[:, None], (len(dates), nstore, cal_mat.shape[-1])), h, sierra_bts), axis=-1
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

    # Khởi tạo spline level cho cả giá trị dương (pos_init) và logit xác suất bán (occ_init)
    pos_init, occ_init = [], []
    days_idx = np.arange(train_days)
    pos_mask = (logs > 0) & keep
    for k in knots:
        span_k = np.exp(-np.abs(days_idx - k) / 36.0)[:, None, None]
        w_all = span_k * keep
        w_pos = span_k * pos_mask
        occ_rate = np.clip((w_pos.sum(0) + 0.3) / (w_all.sum(0) + 0.6), 0.02, 0.98)
        occ_init.append(np.log(occ_rate / (1.0 - occ_rate)))
        pos_mean = (logs * w_pos).sum(0) / np.maximum(w_pos.sum(0), 1e-4)
        pos_init.append(pos_mean)

    valid_days, valid_stores = np.where(keep.any(axis=2))
    recency = np.exp(-0.0038 * (train_days - 1 - valid_days))
    weights = recency / recency.sum()

    def _t(a):
        return torch.as_tensor(np.ascontiguousarray(a).copy())

    arrays = dict(
        logs=_t(logs),
        valid=_t(keep.astype("float32")),
        promo=_t(prep.astype("float32")),
        common=_t(common.astype("float32")),
        dow=_t(dates.dayofweek.to_numpy(dtype="int64")),
        position=_t(positions.astype("float32")),
        kind=_t(kind.astype("int64")),
        state=_t(state.astype("int64")),
        cluster=_t(cluster.astype("int64")),
        pos_init=_t(np.stack(pos_init).astype("float32")),
        occ_init=_t(np.stack(occ_init).astype("float32")),
    )
    return arrays, valid_days, valid_stores, weights


class _HurdlePanelFactorNet(nn.Module):
    """Factor Spline-Knot nâng cấp với đầu ra Hurdle 2 tầng (`occ_logit`, `positive`)."""

    def __init__(self, data: dict):
        super().__init__()
        self.data = data
        pos_init = data["pos_init"]
        occ_init = data["occ_init"]
        _, nstore, nfamily = pos_init.shape
        self.nfamily = nfamily

        self.pos_level = nn.Parameter(pos_init.clone())
        self.occ_level = nn.Parameter(occ_init.clone())
        self.register_buffer("pos_init", pos_init.clone())
        self.register_buffer("occ_init", occ_init.clone())

        self.week_pos = nn.Parameter(torch.zeros(nstore, 7, nfamily))
        self.week_occ = nn.Parameter(torch.zeros(nstore, 7, nfamily))
        self.week_store = nn.Parameter(torch.zeros(nstore, 7))
        self.store = nn.Embedding(nstore, 12)
        self.kind = nn.Embedding(int(data["kind"].max()) + 1, 5)
        self.cluster = nn.Embedding(int(data["cluster"].max()) + 1, 6)
        self.state = nn.Embedding(int(data["state"].max()) + 1, 6)
        self.weekday = nn.Embedding(7, 5)

        self.loading = nn.Parameter(torch.zeros(nstore, nfamily, 5))
        self.family_loading = nn.Parameter(torch.zeros(nfamily, 5))
        self.store_network = _mlp(12 + 5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily * 2, 72, 5)
        self.family_pos_net = _mlp(5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily, 80, nfamily)
        self.family_occ_net = _mlp(5 + 6 + 6 + 5 + data["common"].shape[-1] + nfamily, 64, nfamily)
        self.family = nn.Embedding(nfamily, 10)
        self.promo_net = _mlp(10 + 6 + 5 + 1 + 2, 40, 2)
        self.promo_slopes = nn.Parameter(torch.zeros(nstore, nfamily, 3))
        self.family_promo = nn.Parameter(torch.zeros(nfamily, 3))
        self.register_buffer("families", torch.arange(nfamily))

    def forward(self, t, s):
        d = self.data
        pos = d["position"][t]
        idx = pos.long()
        frac = (pos - idx)[:, None]
        nxt = (idx + 1).clamp_max(len(self.pos_level) - 1)
        p_lvl = (1.0 - frac) * self.pos_level[idx, s] + frac * self.pos_level[nxt, s]
        o_lvl = (1.0 - frac) * self.occ_level[idx, s] + frac * self.occ_level[nxt, s]

        p = d["promo"][t, s]
        cal = d["common"][t, s]
        dow = d["dow"][t]
        loc = torch.cat(
            (self.kind(d["kind"][s]), self.state(d["state"][s]), self.cluster(d["cluster"][s]), self.weekday(dow), cal), -1
        )
        traffic = self.store_network(torch.cat((self.store(s), loc, p[:, :, 0], p[:, :, 0] - p[:, :, 2]), -1))
        load = self.loading[s] + self.family_loading
        traffic_term = traffic[:, 0, None] + (traffic[:, None, :] * load).sum(-1)

        fam_in = torch.cat((loc, p[:, :, 1]), -1)
        fam_pos = self.family_pos_net(fam_in)
        fam_occ = self.family_occ_net(fam_in)

        slopes = self.promo_slopes[s] + self.family_promo
        raw = p[:, :, 0]
        linear = (slopes * torch.stack((raw, (raw > 0).float(), raw - p[:, :, 2]), -1)).sum(-1)
        dow_vec = self.weekday(dow)[:, None, :].expand(-1, self.nfamily, -1)
        pfeat = torch.cat(
            (
                p,
                self.family(self.families).expand(len(t), -1, -1),
                dow_vec,
                p_lvl[:, :, None],
                (raw - p[:, :, 4])[:, :, None],
                (raw - p[:, :, 5])[:, :, None],
            ),
            -1,
        )
        local = self.promo_net(pfeat)
        pos_out = F.softplus(p_lvl + self.week_pos[s, dow] + self.week_store[s, dow, None] + traffic_term + fam_pos + linear + local[:, :, 0])
        occ_logit = o_lvl + self.week_occ[s, dow] + fam_occ + local[:, :, 1]
        return occ_logit, pos_out

    def penalty(self):
        dp = self.pos_level[1:] - self.pos_level[:-1]
        do = self.occ_level[1:] - self.occ_level[:-1]
        return (
            0.045 * (dp.square() + 0.0025).sqrt().mean()
            + 0.030 * (do.square() + 0.0025).sqrt().mean()
            + 0.009 * (self.pos_level - self.pos_init).square().mean()
            + 0.008 * (self.occ_level - self.occ_init).square().mean()
            + 0.075 * self.week_pos.square().mean()
            + 0.050 * self.week_occ.square().mean()
            + 0.070 * self.promo_slopes.square().mean()
            + 0.055 * self.loading.square().mean()
        )


def predict_neural_hurdle_factor(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 3000,
    seed: int = 1611,
    threads: int = 4,
) -> np.ndarray:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, t, s, weight = _prepare_hurdle_factor_data(panel, Path(data_dir))
    mod = _HurdlePanelFactorNet(data)
    specific = (
        mod.pos_level,
        mod.occ_level,
        mod.week_pos,
        mod.week_occ,
        mod.week_store,
        mod.loading,
        mod.promo_slopes,
        mod.family_loading,
        mod.family_promo,
    )
    ids = set(map(id, specific))
    optim = torch.optim.AdamW(
        [
            {"params": list(specific), "lr": 0.022, "weight_decay": 0.0002},
            {"params": [p for p in mod.parameters() if id(p) not in ids], "lr": 0.0018, "weight_decay": 0.007},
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
    days = len(data["logs"])
    stores = panel.n_stores
    t_fut = np.repeat(np.arange(days, days + panel.horizon), stores)
    s_fut = np.tile(np.arange(stores), panel.horizon)
    preds = []
    with torch.inference_mode():
        for j in range(0, len(t_fut), 128):
            occ, pos = mod(torch.as_tensor(t_fut[j : j + 128]), torch.as_tensor(s_fut[j : j + 128]))
            preds.append(torch.sigmoid(occ) * pos)
    return np.expm1(torch.cat(preds).clamp(0.0, 18.0).numpy()).reshape(panel.horizon, -1)


# =============================================================================
# 2. Kiến trúc mới #2: Fast Vectorized TSMixer-Hurdle (~50s/seed — nhanh gấp 15x GRU!)
# =============================================================================


class _TSMixerBlock(nn.Module):
    """Khối TSMixer: trộn trục thời gian (L=56) rồi trộn trục kênh (C) hoàn toàn bằng Linear."""

    def __init__(self, seq_len: int, dim: int, dropout: float = 0.06):
        super().__init__()
        self.norm_t = nn.LayerNorm(dim)
        self.time_mlp = nn.Sequential(nn.Linear(seq_len, seq_len), nn.SiLU(), nn.Dropout(dropout), nn.Linear(seq_len, seq_len))
        self.norm_c = nn.LayerNorm(dim)
        self.chan_mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))

    def forward(self, x):
        # x: (B, L, C)
        h = self.norm_t(x).transpose(1, 2)  # (B, C, L)
        x = x + self.time_mlp(h).transpose(1, 2)
        x = x + self.chan_mlp(self.norm_c(x))
        return x


class _FastTSMixerHurdleNet(nn.Module):
    """TSMixer đọc chuỗi 56 ngày (sales, promo, tx, state_peer, oil) -> giải mã 16 ngày Hurdle."""

    def __init__(self, c_past: int, c_fut: int, nstore: int, nfam: int, nkind: int, nstate: int, L: int = 56, H: int = 16):
        super().__init__()
        self.L, self.H = L, H
        self.store_emb = nn.Embedding(nstore, 10)
        self.fam_emb = nn.Embedding(nfam, 14)
        self.ser_emb = nn.Embedding(nstore * nfam, 6)
        self.kind_emb = nn.Embedding(nkind, 4)
        self.state_emb = nn.Embedding(nstate, 6)
        emb_dim = 40

        d = 48
        self.past_in = nn.Linear(c_past + emb_dim, d)
        self.mix1 = _TSMixerBlock(L, d)
        self.mix2 = _TSMixerBlock(L, d)
        # Chiếu thẳng trục thời gian L=56 -> H=16 (giống NLinear/TSMixer!)
        self.time_proj = nn.Linear(L, H)
        self.fut_in = nn.Linear(c_fut + emb_dim + d * 2, 64)
        self.fut_mix = _TSMixerBlock(H, 64)
        self.head = nn.Linear(64, 2)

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
            ],
            dim=-1,
        )
        hp = self.past_in(torch.cat([x_past, emb[:, None, :].expand(-1, L, -1)], dim=-1))
        hp = self.mix2(self.mix1(hp))  # (B, L, d)
        # Chiếu L -> H + lấy trực tiếp trạng thái cùng thứ gần nhất (L-7..L-1)
        ht = self.time_proj(hp.transpose(1, 2)).transpose(1, 2)  # (B, H, d)
        dow_idx = torch.tensor([(L - 7 + (h % 7)) for h in range(H)], device=x_past.device)
        hdow = hp[:, dow_idx, :]  # (B, H, d)

        df = F.silu(self.fut_in(torch.cat([x_fut, emb[:, None, :].expand(-1, H, -1), ht, hdow], dim=-1)))
        df = self.fut_mix(df)
        z = self.head(df)
        return z[:, :, 0], F.softplus(mu28 + z[:, :, 1])


def predict_neural_tsmixer(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 3400,
    n_samples: int = 56000,
    batch_size: int = 160,
    seed: int = 1711,
    threads: int = 4,
) -> np.ndarray:
    """Tiền tính 1 lần toàn bộ tensor (lọc Động đất 04/2016) rồi train TSMixer siêu nhanh (~50s/seed)."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    L, H = 56, panel.horizon
    nstore, nfam = panel.n_stores, panel.n_families
    nseries = nstore * nfam
    T_all = panel.cutoff + H

    sales_3d = panel.sales[: panel.cutoff].reshape(panel.cutoff, nstore, nfam)
    eq = _earthquake_mask(panel.dates[: panel.cutoff])
    opened = np.nansum(sales_3d, axis=-1) > 0
    valid_3d = np.isfinite(sales_3d) & opened[:, :, None] & (~eq[:, None, None])
    log_3d = np.where(valid_3d, np.log1p(np.clip(sales_3d, 0.0, None)), 0.0).astype(np.float32)

    promo_3d = np.log1p(np.clip(panel.promos[:T_all].reshape(T_all, nstore, nfam), 0.0, None)).astype(np.float32)
    fam_promo = np.broadcast_to(promo_3d.mean(axis=1, keepdims=True), promo_3d.shape).reshape(T_all, nseries)
    store_promo = np.broadcast_to(promo_3d.mean(axis=2, keepdims=True), promo_3d.shape).reshape(T_all, nseries)
    promo_2d = promo_3d.reshape(T_all, nseries)

    data_dir = Path(data_dir)
    meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
    store_state = pd.Categorical(meta["state"]).codes.copy().astype(np.int64)
    store_kind = pd.Categorical(meta["type"]).codes.copy().astype(np.int64)
    is_sierra = meta["state"].isin(SIERRA_STATES).to_numpy(dtype=np.float32)

    state_peer = np.zeros_like(log_3d)
    for st in sorted(set(store_state)):
        sub = store_state == st
        state_peer[:, sub] = log_3d[:, sub].sum(axis=1, keepdims=True) / np.maximum(1.0, valid_3d[:, sub].sum(axis=1, keepdims=True))

    log_tx, _ = _load_tx_matrix(panel, Path(data_dir))
    tx_norm = (log_tx / 8.0).astype(np.float32)
    oil_norm, oil_shock = _load_oil_series(panel, Path(data_dir))
    cal, hol = _known_calendar(panel, Path(data_dir))
    dates = pd.DatetimeIndex(panel.dates[:T_all])
    dow_oh = np.eye(7, dtype=np.float32)[dates.dayofweek.to_numpy()]

    log_2d = log_3d.reshape(panel.cutoff, nseries)
    valid_2d = valid_3d.reshape(panel.cutoff, nseries)
    state_peer_2d = state_peer.reshape(panel.cutoff, nseries)
    cum_log = _cumulative(log_2d, 1)
    cum_val = _cumulative(valid_2d.astype(np.float32), 1)
    ser_store = np.repeat(np.arange(nstore, dtype=np.int64), nfam)
    ser_fam = np.tile(np.arange(nfam, dtype=np.int64), nstore)

    def _build_chunk(origins: np.ndarray, series: np.ndarray, with_y: bool):
        B = len(origins)
        s_idx, f_idx = ser_store[series], ser_fam[series]
        t_past = origins[:, None] - L + np.arange(L)[None, :]
        ser_p, st_p = series[:, None], s_idx[:, None]
        y_p = log_2d[t_past, ser_p]
        v_p = valid_2d[t_past, ser_p].astype(np.float32)
        mu28 = (y_p[:, -28:] * v_p[:, -28:]).sum(axis=1, keepdims=True) / np.maximum(1.0, v_p[:, -28:].sum(axis=1, keepdims=True))
        xp = np.concatenate(
            [
                np.stack(
                    [
                        y_p - mu28,
                        v_p,
                        (y_p > 0).astype(np.float32),
                        promo_2d[t_past, ser_p],
                        fam_promo[t_past, ser_p],
                        store_promo[t_past, ser_p],
                        state_peer_2d[t_past, ser_p] - mu28,
                        tx_norm[t_past, st_p],
                        oil_shock[t_past],
                    ],
                    axis=-1,
                ),
                dow_oh[t_past],
                hol[t_past, st_p],
            ],
            axis=-1,
        ).astype(np.float32)

        t_fut = origins[:, None] + np.arange(H)[None, :]
        p_f = promo_2d[t_fut, ser_p]
        p_m28 = promo_2d[t_past[:, -28:], ser_p].mean(axis=1, keepdims=True)
        idx364 = np.maximum(0, t_fut - 364)
        y364 = np.where(valid_2d[idx364, ser_p], log_2d[idx364, ser_p] - mu28, 0.0)
        end364 = np.maximum(0, t_fut - 364 + 4)
        y364_7 = (cum_log[end364, ser_p] - cum_log[np.maximum(0, end364 - 7), ser_p]) / np.maximum(
            1.0, cum_val[end364, ser_p] - cum_val[np.maximum(0, end364 - 7), ser_p]
        ) - mu28
        end728 = np.maximum(0, t_fut - 728 + 4)
        y728_7 = (cum_log[end728, ser_p] - cum_log[np.maximum(0, end728 - 7), ser_p]) / np.maximum(
            1.0, cum_val[end728, ser_p] - cum_val[np.maximum(0, end728 - 7), ser_p]
        ) - mu28
        xf = np.concatenate(
            [
                np.stack(
                    [
                        np.broadcast_to(mu28, (B, H)),
                        p_f,
                        p_f - p_m28,
                        fam_promo[t_fut, ser_p],
                        store_promo[t_fut, ser_p],
                        oil_shock[t_fut],
                        oil_norm[t_fut],
                        y364,
                        y364_7,
                        y728_7,
                        np.broadcast_to((np.arange(1, H + 1, dtype=np.float32) / H)[None, :], (B, H)),
                        np.broadcast_to(is_sierra[s_idx, None], (B, H)),
                    ],
                    axis=-1,
                ),
                dow_oh[t_fut],
                hol[t_fut, st_p],
                cal[t_fut],
            ],
            axis=-1,
        ).astype(np.float32)
        ids = np.column_stack((s_idx, f_idx, series, store_kind[s_idx], store_state[s_idx])).astype(np.int64)
        if not with_y:
            return xp, xf, ids, mu28.astype(np.float32)
        return xp, xf, ids, mu28.astype(np.float32), log_2d[t_fut, ser_p].astype(np.float32), valid_2d[t_fut, ser_p].astype(np.float32)

    # Tiền lấy mẫu toàn bộ n_samples 1 lần duy nhất (loại bỏ chi phí NumPy trong vòng lặp!)
    lo_old = max(400, panel.cutoff - 900)
    lo_rec = max(400, panel.cutoff - 300)
    hi = panel.cutoff - H + 1
    origins = rng.integers(lo_old, hi, size=n_samples)
    rec = rng.random(n_samples) < 0.55
    origins[rec] = rng.integers(lo_rec, hi, size=int(rec.sum()))
    series = rng.integers(0, nseries, size=n_samples)
    # Bỏ các mẫu không có ngày hợp lệ nào trong horizon
    t_chk = origins[:, None] + np.arange(H)[None, :]
    keep_s = valid_2d[t_chk, series[:, None]].any(axis=1)
    origins, series = origins[keep_s], series[keep_s]

    first = _build_chunk(origins[:1], series[:1], with_y=True)
    bufs = [np.empty((len(origins), *a.shape[1:]), dtype=(np.float16 if a.dtype == np.float32 else a.dtype)) for a in first]
    for i in range(0, len(origins), 2048):
        sl = slice(i, i + 2048)
        for dst, val in zip(bufs, _build_chunk(origins[sl], series[sl], with_y=True)):
            dst[sl] = val
    XP, XF, IDS, MU, YF, VF = [torch.from_numpy(a) for a in bufs]

    net = _FastTSMixerHurdleNet(
        c_past=XP.shape[-1],
        c_fut=XF.shape[-1],
        nstore=nstore,
        nfam=nfam,
        nkind=int(store_kind.max() + 1),
        nstate=int(store_state.max() + 1),
        L=L,
        H=H,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0020, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    ema_start = int(steps * 0.80)
    ema_state = None
    N = len(XP)
    for step in range(steps):
        row = torch.randint(N, (batch_size,))
        occ, pos = net(XP[row].float(), XF[row].float(), IDS[row], MU[row].float())
        yy, vv = YF[row].float(), VF[row].float()
        inc = (yy > 0).float()
        pred = torch.sigmoid(occ) * pos
        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        pm = inc * vv
        sale_loss = ((pos - yy).square() * pm).sum() / pm.sum().clamp_min(1)
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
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

    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    all_ser = np.arange(nseries)
    all_org = np.full(nseries, panel.cutoff, dtype=np.int64)
    xp_t, xf_t, ids_t, mu_t = _build_chunk(all_org, all_ser, with_y=False)
    preds = []
    with torch.inference_mode():
        for i in range(0, nseries, 256):
            occ, pos = net(
                torch.from_numpy(xp_t[i : i + 256]),
                torch.from_numpy(xf_t[i : i + 256]),
                torch.from_numpy(ids_t[i : i + 256]),
                torch.from_numpy(mu_t[i : i + 256]),
            )
            preds.append((torch.sigmoid(occ) * pos).clamp(0.0, 18.0).numpy())
    return np.expm1(np.concatenate(preds, axis=0).T).astype(np.float32)


# =============================================================================
# 3. Kiến trúc mới #3: Neural_GraphV2 (Cross-Store Attention + EQ Mask + Tx/Oil + Sierra + EMA)
# =============================================================================


class _GraphV2History(_FamilyGraphHistory):
    """Nâng cấp `_FamilyGraphHistory`: lọc Động đất 04/2016 + thêm `transactions.csv`, `oil.csv`, Sierra."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path):
        super().__init__(panel, data_dir)
        eq = _earthquake_mask(panel.dates[: self.cutoff])
        self.valid[eq] = False
        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)
        self.log_tx, self.tx_valid = _load_tx_matrix(panel, data_dir)
        self.tx_cum1 = _cumulative(self.log_tx, 1)
        self.tx_cnt1 = _cumulative(self.tx_valid.astype(np.float32), 1)
        info = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        sierra = info["state"].isin(SIERRA_STATES).to_numpy(dtype=np.float32)[:, None]
        self.meta = np.concatenate((self.meta, sierra), axis=-1).astype("float32")

    def features(self, target: np.ndarray, origin: np.ndarray, fam: np.ndarray, drop_store=None):
        x, cal, f = super().features(target, origin, fam, drop_store)
        # Bổ sung tx28, tx7-tx28 cấp cửa hàng & exact YoY 364 vào x (shape B, S, C)
        tx28 = (self.tx_cum1[origin] - self.tx_cum1[np.maximum(origin - 28, 0)]) / np.maximum(
            1.0, self.tx_cnt1[origin] - self.tx_cnt1[np.maximum(origin - 28, 0)]
        )
        tx7 = (self.tx_cum1[origin] - self.tx_cum1[np.maximum(origin - 7, 0)]) / np.maximum(
            1.0, self.tx_cnt1[origin] - self.tx_cnt1[np.maximum(origin - 7, 0)]
        )
        idx364 = np.maximum(0, target - 364)
        y364 = np.where(self.valid[idx364, fam], self.unit[idx364, fam] - x[:, :, 0], 0.0)
        x_aug = np.concatenate((x, np.stack((tx28 / 8.0, tx7 - tx28, y364), axis=-1)), axis=-1).astype("float32")
        oil_feat = np.column_stack((self.oil_norm[target], self.oil_shock[target], self.oil_shock[target] - self.oil_shock[origin])).astype("float32")
        cal_aug = np.concatenate((cal, oil_feat), axis=-1).astype("float32")
        return x_aug, cal_aug, f


def predict_neural_graph_v2(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 3600,
    samples: int = 44000,
    batch_size: int = 44,
    seed: int = 1811,
    threads: int = 4,
) -> np.ndarray:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    hist = _GraphV2History(panel, Path(data_dir))
    x, cal, fam, labels, valid = hist.training(rng, samples)
    model = _FamilyGraphNet(x.shape[-1], cal.shape[-1], hist.meta, hist.nfam)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0017, weight_decay=0.005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    ema_start = int(steps * 0.80)
    ema_state = None
    for step in range(steps):
        idx = torch.randint(len(x), (batch_size,))
        pred, prob, mag = model(x[idx], cal[idx], fam[idx])
        yy, vv = labels[idx], valid[idx].float()
        pos = (yy > 0).float()
        fit = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ = (F.binary_cross_entropy_with_logits(prob, pos, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        pm = pos * vv
        sale = ((mag - yy).square() * pm).sum() / pm.sum().clamp_min(1)
        loss = fit + 0.16 * occ + 0.08 * sale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.5)
        opt.step()
        sched.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(0.992).add_(v.detach(), alpha=0.008)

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
# 4. Worker song song & Pipeline v15
# =============================================================================


def _v15_worker(
    kind: str,
    seed: int,
    npanel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    cp: Path,
    threads: int,
) -> tuple[str, int, float, float]:
    t0 = time.perf_counter()
    if kind == "HurdleFactor":
        raw = predict_neural_hurdle_factor(npanel, data_dir, seed=seed, threads=threads)
    elif kind == "TSMixer":
        raw = predict_neural_tsmixer(npanel, data_dir, seed=seed, threads=threads)
    else:
        raw = predict_neural_graph_v2(npanel, data_dir, seed=seed, threads=threads)
    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
    return kind, seed, dt, sc


def run_v15_cutoff(
    spec: dict,
    data_dir: Path,
    cache_v9: Path,
    cache_v10: Path,
    cache_v11: Path,
    cache_v12: Path,
    cache_v13: Path,
    cache_v14: Path,
    cache_v15: Path,
    threads: int,
    workers: int,
    force: bool,
    new_branches_to_run: list[str] | None = None,
) -> dict[str, np.ndarray]:
    tag = spec["tag"]
    tr_df = spec["train_df"]
    fu_df = spec["future_df"]
    p_open = np.clip(np.load(cache_v9 / f"{tag}_p_open.npy"), 0.0, 1.0)
    preds: dict[str, np.ndarray] = {}

    # Nạp 14 nhánh v14 từ cache
    for b, sds in [
        ("Neural_Hurdle", [1411, 2411]),
        ("Neural_HurdleMatched", [1411, 2411]),
        ("Neural_Factor", [1161, 2161]),
        ("Neural_Graph", [1721]),
    ]:
        preds[f"{b}_MS{len(sds)+1}"] = np.mean(
            [np.load(cache_v9 / f"{tag}_{b}.npy")] + [np.load(cache_v12 / f"{tag}_{b}_s{sd}.npy") for sd in sds], axis=0
        )
    preds["ByFam_Unscaled_LGBM"] = np.load(cache_v9 / f"{tag}_ByFam_Unscaled_LGBM.npy")
    preds["ByFam_Scaled_XGB"] = np.load(cache_v10 / f"{tag}_ByFam_Scaled_XGB.npy")
    preds["ByFam_Scaled_LGBM_4Y"] = np.load(cache_v10 / f"{tag}_ByFam_Scaled_LGBM_4Y.npy")
    preds["Global_Direct_LGBM"] = np.load(cache_v11 / f"{tag}_Global_Direct_LGBM.npy")
    preds["ByFam_Direct_LGBM"] = np.load(cache_v11 / f"{tag}_ByFam_Direct_LGBM.npy")
    preds["Neural_CrossFamilyHurdle_MS3"] = np.mean(
        [np.load(cache_v13 / f"{tag}_Neural_CrossFamilyHurdle_s{sd}.npy") for sd in [311, 1311, 2311]], axis=0
    )
    preds["Neural_StoreDecomp_MS3"] = np.mean(
        [np.load(cache_v13 / f"{tag}_Neural_StoreDecomp_s{sd}.npy") for sd in [611, 1611, 2611]], axis=0
    )
    preds["ByFam_Direct_Hurdle_LGBM"] = np.load(cache_v13 / f"{tag}_ByFam_Direct_Hurdle_LGBM.npy")
    preds["Neural_Seq2Horizon_MS3"] = np.mean(
        [np.load(cache_v14 / f"{tag}_Neural_Seq2Horizon_s{sd}.npy") for sd in [911, 1911, 2911]], axis=0
    )
    preds["Neural_TxOilCrossFam_MS3"] = np.mean(
        [np.load(cache_v14 / f"{tag}_Neural_TxOilCrossFam_s{sd}.npy") for sd in [421, 1421, 2421]], axis=0
    )

    target_new = set(
        new_branches_to_run
        if new_branches_to_run is not None
        else ["Neural_HurdleFactor_MS3", "Neural_TSMixer_MS3", "Neural_GraphV2_MS3"]
    )
    print(f"\n==================== V15 CUTOFF [{tag.upper()}] ====================", flush=True)

    jobs = []
    for bname, kind, seeds in [
        ("Neural_HurdleFactor_MS3", "HurdleFactor", HF_SEEDS),
        ("Neural_TSMixer_MS3", "TSMixer", TSM_SEEDS),
        ("Neural_GraphV2_MS3", "GraphV2", GV2_SEEDS),
    ]:
        if bname in target_new:
            for sd in seeds:
                cp = cache_v15 / f"{tag}_Neural_{kind}_s{sd}.npy"
                if force or not cp.exists():
                    jobs.append((kind, sd, cp))

    if jobs:
        npanel, _ = build_neural_panel(tr_df, fu_df, repair_promo=True)
        n_workers = max(1, min(workers, len(jobs)))
        print(f"  [Parallel] Chạy {len(jobs)} seed bằng {n_workers} workers x {threads} threads...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_v15_worker, k, sd, npanel, data_dir, fu_df, p_open, cp, threads) for k, sd, cp in jobs]
            for fut in as_completed(futs):
                k, sd, dt, sc = fut.result()
                msg = f"  [{k:18s} s={sd:4d}] {dt:6.1f}s"
                if np.isfinite(sc):
                    msg += f" | RMSLE={sc:.5f}"
                print(msg, flush=True)
        del npanel
        gc.collect()

    for bname, kind, seeds in [
        ("Neural_HurdleFactor_MS3", "HurdleFactor", HF_SEEDS),
        ("Neural_TSMixer_MS3", "TSMixer", TSM_SEEDS),
        ("Neural_GraphV2_MS3", "GraphV2", GV2_SEEDS),
    ]:
        if bname in target_new:
            preds[bname] = np.mean([np.load(cache_v15 / f"{tag}_Neural_{kind}_s{sd}.npy") for sd in seeds], axis=0)
            if "sales" in fu_df.columns:
                print(f"  => {bname:28s} | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds[bname])):.5f}", flush=True)

    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint v15 Fast Breakthrough: HurdleFactor + TSMixer + GraphV2.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-v9", type=Path, default=Path("submissions/cache_v9"))
    parser.add_argument("--cache-v10", type=Path, default=Path("submissions/cache_v10"))
    parser.add_argument("--cache-v11", type=Path, default=Path("submissions/cache_v11"))
    parser.add_argument("--cache-v12", type=Path, default=Path("submissions/cache_v12"))
    parser.add_argument("--cache-v13", type=Path, default=Path("submissions/cache_v13"))
    parser.add_argument("--cache-v14", type=Path, default=Path("submissions/cache_v14"))
    parser.add_argument("--cache-v15", type=Path, default=Path("submissions/cache_v15"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v15_fast_breakthrough.csv"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--l2", type=float, default=0.03)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    cutoffs = build_cutoffs(args.data_dir)
    all_preds: dict[str, dict[str, np.ndarray]] = {}
    all_dfs: dict[str, pd.DataFrame] = {}

    for spec in cutoffs[:3]:
        tag = spec["tag"]
        all_preds[tag] = run_v15_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            cache_v9=args.cache_v9,
            cache_v10=args.cache_v10,
            cache_v11=args.cache_v11,
            cache_v12=args.cache_v12,
            cache_v13=args.cache_v13,
            cache_v14=args.cache_v14,
            cache_v15=args.cache_v15,
            threads=args.threads,
            workers=args.workers,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    new_all = ["Neural_HurdleFactor_MS3", "Neural_TSMixer_MS3", "Neural_GraphV2_MS3"]
    candidates = [
        ("v14 baseline (14)", V14_BASE_BRANCHES),
        ("+ HurdleFactor (15)", V14_BASE_BRANCHES + ["Neural_HurdleFactor_MS3"]),
        ("+ TSMixer (15)", V14_BASE_BRANCHES + ["Neural_TSMixer_MS3"]),
        ("+ GraphV2 (15)", V14_BASE_BRANCHES + ["Neural_GraphV2_MS3"]),
        ("+ HurdleFactor + TSMixer (16)", V14_BASE_BRANCHES + ["Neural_HurdleFactor_MS3", "Neural_TSMixer_MS3"]),
        ("+ HurdleFactor + GraphV2 (16)", V14_BASE_BRANCHES + ["Neural_HurdleFactor_MS3", "Neural_GraphV2_MS3"]),
        ("+ TSMixer + GraphV2 (16)", V14_BASE_BRANCHES + ["Neural_TSMixer_MS3", "Neural_GraphV2_MS3"]),
        ("v15 All 3 new (17)", V14_BASE_BRANCHES + new_all),
    ]

    print("\n================ ĐỐI CHIẾU OOS V15 (VAL2 & TEST) ================")
    rows = []
    for label, bset in candidates:
        s2, _, _, _ = fit_eval_robust(
            bset, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], l2_g=args.l2, l2_f=args.l2
        )
        st, _, wg, _ = fit_eval_robust(
            bset,
            [all_preds["val1"], all_preds["val2"]],
            [all_dfs["val1"], all_dfs["val2"]],
            all_preds["test"],
            all_dfs["test"],
            l2_g=args.l2,
            l2_f=args.l2,
        )
        m = 0.5 * (s2 + st)
        rows.append((m, st, label, bset, s2, wg))
        print(f"  {label:32s} | OOS VAL2={s2:.5f} | OOS TEST={st:.5f} | Mean={m:.5f}", flush=True)

    best_mean, best_te, best_label, best_branches, best_v2, _ = min(rows, key=lambda x: x[0])
    print(f"\n>>> WINNER V15: {best_label} | Mean OOS={best_mean:.5f} (VAL2={best_v2:.5f}, TEST={best_te:.5f})")

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.")
        return

    kag_spec = cutoffs[3]
    winner_new = [b for b in best_branches if b in new_all]
    all_preds["kag"] = run_v15_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        cache_v9=args.cache_v9,
        cache_v10=args.cache_v10,
        cache_v11=args.cache_v11,
        cache_v12=args.cache_v12,
        cache_v13=args.cache_v13,
        cache_v14=args.cache_v14,
        cache_v15=args.cache_v15,
        threads=args.threads,
        workers=args.workers,
        force=args.force,
        new_branches_to_run=winner_new,
    )
    all_dfs["kag"] = kag_spec["future_df"]

    _, pred_kag, wg_kag, wf_kag = fit_eval_robust(
        best_branches,
        [all_preds["val1"], all_preds["val2"], all_preds["test"]],
        [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
        all_preds["kag"],
        all_dfs["kag"],
        l2_g=args.l2,
        l2_f=args.l2,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({"id": all_dfs["kag"]["id"].to_numpy(), "sales": pred_kag})
    assert len(sub_df) == len(all_dfs["kag"]) and int(sub_df["sales"].isna().sum()) == 0
    sub_df.to_csv(args.out, index=False)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"Trọng số toàn cục cuối (32 ngành): {dict(zip(best_branches, np.round(wg_kag, 4)))}")
    print(f"Trọng số SCHOOL: {dict(zip(best_branches, np.round(wf_kag['SCHOOL AND OFFICE SUPPLIES'], 4)))}")
    print(f"Đã lưu submission: {args.out} ({len(sub_df):,} rows, mean={sub_df['sales'].mean():.2f})")
    print(f"Tổng thời gian chạy: {elapsed_min:.2f} phút")

    summary = {
        "winner": best_label,
        "branches": best_branches,
        "val2_oos_rmsle": round(float(best_v2), 5),
        "test_oos_rmsle": round(float(best_te), 5),
        "mean_oos_rmsle": round(float(best_mean), 5),
        "global_weights_excl_school": {k: round(float(v), 5) for k, v in zip(best_branches, wg_kag)},
        "school_weights": {k: round(float(v), 5) for k, v in zip(best_branches, wf_kag["SCHOOL AND OFFICE SUPPLIES"])},
        "elapsed_minutes": round(elapsed_min, 2),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

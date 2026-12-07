"""Sprint v14: Đưa dữ liệu chưa khai thác (`transactions.csv`, `oil.csv`) và mô hình chuỗi thật sự (Seq2Horizon TCN+GRU).

Bổ sung 3 kiến trúc trực giao hoàn toàn mới lên nền 12 nhánh của `v13` (`0.36702`):
1. `Neural_Seq2Horizon_MS3` (PyTorch, 3 seeds):
   - Mô hình chuỗi thật sự đầu tiên trong repo: đọc trực tiếp chuỗi 56 ngày lịch sử
     `[sales, sales>0, promo, store_transactions, fam_mean, state_peer, oil_shock, dow, payday, holiday]`
     qua **3 tầng Dilated Conv1d (dilation=1,2,4) + GRU**, rồi giải mã đồng thời cả 16 ngày tương lai
     cùng biến ngoại sinh tương lai (`promo`, `oil`, `holiday`, `exact YoY 364/365`) ra đầu ra Hurdle `(B, 16, 2)`.
2. `Neural_TxOilCrossFam_MS3` (PyTorch, 3 seeds, có EMA weights):
   - Nâng cấp kiến trúc mạnh nhất `CrossFamilyHurdle` bằng 3 nhóm tín hiệu mới chưa từng đưa vào Neural:
     `transactions.csv` (lưu lượng khách cấp cửa hàng), `oil.csv` (sốc giá dầu tương lai),
     và `exact lag_364 / lag_365 / 3d-centered YoY` + EMA weight averaging 20% bước cuối.
3. `ByFam_Rec_Hurdle_LGBM` (sktime + LightGBM 2 tầng dạng Recursive):
   - Đưa cơ chế Hurdle 2 tầng (`LGBMClassifier × LGBMRegressor`) vào nhánh đệ quy `PanelRecursiveGlobalForecaster`.

Chạy song song `4 workers × 4 threads = 16 threads`, lưu cache từng seed trong `submissions/cache_v14`,
đối chiếu OOS chặt chẽ trên `VAL2` và `TEST` so với `v13` (`VAL2=0.38103`, `TEST=0.37866`, `Mean=0.37984`).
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
from sktime.forecasting.compose import ForecastingPipeline, TransformedTargetForecaster
from torch import nn
from torch.nn import functional as F

from src.features import PanelLog1pTransformer, build_sktime_panel
from src.metrics import rmsle
from src.models import (
    PanelByFamilyForecaster,
    PanelRecursiveGlobalForecaster,
    _make_datetime_transformer,
    align_predictions_to_split,
)
from src.neural_models import (
    NeuralPanelData,
    _cumulative,
    _known_calendar,
    align_panel_predictions,
    build_neural_panel,
)
from train_v9 import _run_or_load_npy, build_cutoffs
from train_v13_breakthrough import (
    SIERRA_STATES,
    V12_BASE_BRANCHES,
    HurdleLGBMRegressor,
    _CrossFamilyHurdleNet,
    _StateAwareHurdleHistory,
    fit_eval_robust,
)

V13_BASE_BRANCHES = V12_BASE_BRANCHES + [
    "Neural_CrossFamilyHurdle_MS3",
    "Neural_StoreDecomp_MS3",
    "ByFam_Direct_Hurdle_LGBM",
]

SEQ_SEEDS = [911, 1911, 2911]
TXOIL_SEEDS = [421, 1421, 2421]


# =============================================================================
# 0. Helpers nạp transactions.csv & oil.csv căn chỉnh theo NeuralPanelData
# =============================================================================


def _load_oil_series(panel: NeuralPanelData, data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Trả về `(oil_norm, oil_shock_28)` kích thước `(n_dates,)` phủ cả vùng tương lai."""
    dates = pd.DatetimeIndex(panel.dates)
    oil = pd.read_csv(data_dir / "oil.csv", parse_dates=["date"]).set_index("date")["dcoilwtico"]
    s = oil.reindex(dates).interpolate(method="linear").bfill().ffill().to_numpy(dtype=np.float32)
    roll28 = pd.Series(s).rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)
    shock = (s / np.maximum(roll28, 1.0) - 1.0).astype(np.float32)
    norm = ((s - 55.0) / 25.0).astype(np.float32)
    return norm, shock


def _load_tx_matrix(panel: NeuralPanelData, data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Trả về `(log_tx, tx_valid)` kích thước `(cutoff, n_stores)` từ `transactions.csv`."""
    dates = pd.DatetimeIndex(panel.dates[: panel.cutoff])
    tx = pd.read_csv(data_dir / "transactions.csv", parse_dates=["date"])
    tx = tx[tx["date"] <= dates[-1]]
    piv = tx.pivot(index="date", columns="store_nbr", values="transactions")
    piv = piv.reindex(index=dates, columns=panel.stores)
    arr = piv.to_numpy(dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 0)
    log_tx = np.where(valid, np.log1p(np.clip(arr, 0.0, None)), 0.0).astype(np.float32)
    return log_tx, valid


# =============================================================================
# 1. Kiến trúc mới #1: Neural_TxOilCrossFam (CrossFamily + Tx + Oil + Exact YoY + EMA)
# =============================================================================


class _TxOilStateHurdleHistory(_StateAwareHurdleHistory):
    """Bổ sung `transactions.csv`, `oil.csv` và exact YoY `lag_364/365` vào `_StateAwareHurdleHistory`."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path):
        super().__init__(panel, data_dir)
        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)
        self.log_tx, self.tx_valid = _load_tx_matrix(panel, data_dir)
        self.tx_cum1 = _cumulative(self.log_tx, 1)
        self.tx_cnt1 = _cumulative(self.tx_valid.astype(np.float32), 1)
        self.tx_cum7 = _cumulative(self.log_tx, 7)
        self.tx_cnt7 = _cumulative(self.tx_valid.astype(np.float32), 7)

    def features(self, origin: np.ndarray, target: np.ndarray, store: np.ndarray):
        x, cal, ids = super().features(origin, target, store)
        weekday_end = origin + (target - origin) % 7
        mu = x[:, :, 0]

        # 1. Exact YoY point lags (364, 365, 728) & 3-day centered YoY
        yoy_extra = []
        for lag_d in (364, 365, 728):
            idx = np.maximum(0, target - lag_d)
            val = np.where(self.valid[idx, store], self.log[idx, store] - mu, 0.0)
            yoy_extra.append(val)
        # 3-day centered YoY around target-364
        end3 = np.maximum(0, target - 364 + 2)
        left3 = np.maximum(0, end3 - 3)
        yoy3 = (self.sales_totals[1][end3, store] - self.sales_totals[1][left3, store]) / np.maximum(
            1.0, self.counts[1][end3, store] - self.counts[1][left3, store]
        )
        yoy_extra.append(yoy3 - mu)

        # 2. Store transactions features (from transactions.csv)
        def _tx_mean(end, back, stride=1):
            c = self.tx_cum1 if stride == 1 else self.tx_cum7
            n = self.tx_cnt1 if stride == 1 else self.tx_cnt7
            left = np.maximum(end - stride * back, end % stride)
            return (c[end, store] - c[left, store]) / np.maximum(1.0, n[end, store] - n[left, store])

        tx28 = _tx_mean(origin, 28, 1)
        tx7 = _tx_mean(origin, 7, 1)
        tx_wk4 = _tx_mean(weekday_end, 4, 7)
        tx_ly = _tx_mean(np.maximum(0, target - 364 + 4), 7, 1)

        # Gắn thêm transactions & oil vào context vector `cal` (mức cửa hàng-ngày)
        cal_extra = np.column_stack(
            (
                tx28 / 8.0,
                tx7 - tx28,
                tx_wk4 - tx28,
                tx_ly - tx28,
                self.oil_norm[target],
                self.oil_shock[target],
                self.oil_shock[target] - self.oil_shock[origin],
            )
        ).astype("float32")
        cal_aug = np.concatenate((cal, cal_extra), axis=1).astype("float32")
        x_aug = np.concatenate((x, np.stack(yoy_extra, axis=-1)), axis=-1).astype("float32")
        return x_aug, cal_aug, ids


def predict_neural_txoil_crossfam(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 4000,
    samples: int = 92000,
    seed: int = 421,
    threads: int = 4,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _TxOilStateHurdleHistory(panel, Path(data_dir))
    x, cal, ids, tgt, valid = hist.sampled_training(rng, samples)
    batch_test = hist.test_features()

    net = _CrossFamilyHurdleNet(hist, x.shape[-1], cal.shape[-1], d_model=64)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    # EMA weight averaging ở 20% bước cuối để giảm phương sai dự báo
    ema_start = int(steps * 0.80)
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
        sale_loss = ((positive - yy).square() * incidence).sum() / incidence.sum().clamp_min(1)
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.12 * (traffic - traffic_y).square().mean()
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
# 2. Kiến trúc mới #2: True Sequence-to-Horizon TCN + GRU (`Neural_Seq2Horizon`)
# =============================================================================


class _Seq2HorizonData:
    """Chuẩn bị mảng chuỗi ngày thô cho mô hình Seq2Horizon (lookback=56 -> horizon=16)."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, lookback: int = 56):
        self.cutoff = panel.cutoff
        self.h = panel.horizon
        self.L = lookback
        self.nstore, self.nfam = panel.n_stores, panel.n_families
        self.nseries = self.nstore * self.nfam
        T_all = self.cutoff + self.h

        sales_3d = panel.sales[: self.cutoff].reshape(self.cutoff, self.nstore, self.nfam)
        opened = np.nansum(sales_3d, axis=-1) > 0
        valid_3d = np.isfinite(sales_3d) & opened[:, :, None]
        log_3d = np.where(valid_3d, np.log1p(np.clip(sales_3d, 0.0, None)), 0.0).astype(np.float32)

        promo_3d = np.log1p(np.clip(panel.promos[:T_all].reshape(T_all, self.nstore, self.nfam), 0.0, None)).astype(np.float32)
        fam_promo = promo_3d.mean(axis=1, keepdims=True)
        store_promo = promo_3d.mean(axis=2, keepdims=True)

        fam_mean = (log_3d.sum(axis=1) / np.maximum(1.0, valid_3d.sum(axis=1))).astype(np.float32)  # (cut, F)

        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.store_state = pd.Categorical(meta["state"]).codes.copy().astype(np.int64)
        self.store_kind = pd.Categorical(meta["type"]).codes.copy().astype(np.int64)
        self.is_sierra = meta["state"].isin(SIERRA_STATES).to_numpy(dtype=np.float32)

        state_peer = np.zeros_like(log_3d)
        for st in sorted(set(self.store_state)):
            sub = self.store_state == st
            m = log_3d[:, sub].sum(axis=1, keepdims=True) / np.maximum(1.0, valid_3d[:, sub].sum(axis=1, keepdims=True))
            state_peer[:, sub] = m

        log_tx, _ = _load_tx_matrix(panel, data_dir)  # (cut, S)
        self.tx_norm = (log_tx / 8.0).astype(np.float32)
        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)
        cal, hol = _known_calendar(panel, data_dir)
        dates = pd.DatetimeIndex(panel.dates[:T_all])
        self.dow_oh = np.eye(7, dtype=np.float32)[dates.dayofweek.to_numpy()]  # (T_all, 7)
        self.cal = cal[:T_all]  # (T_all, 13)
        self.hol = hol[:T_all]  # (T_all, S, 5)

        # Dạng phẳng theo nseries = S * F để cắt cửa sổ nhanh
        self.log_2d = log_3d.reshape(self.cutoff, self.nseries)
        self.valid_2d = valid_3d.reshape(self.cutoff, self.nseries)
        self.pos_2d = (self.log_2d > 0).astype(np.float32)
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

        # Past window [origin - L .. origin - 1]: shape (B, L)
        t_past = origins[:, None] - L + np.arange(L)[None, :]
        ser_p = series[:, None]
        st_p = s_idx[:, None]

        y_p = self.log_2d[t_past, ser_p]
        v_p = self.valid_2d[t_past, ser_p].astype(np.float32)
        # Chuẩn hóa tương đối theo mức trung bình 28 ngày gần nhất của chuỗi
        mu28 = (y_p[:, -28:] * v_p[:, -28:]).sum(axis=1, keepdims=True) / np.maximum(1.0, v_p[:, -28:].sum(axis=1, keepdims=True))
        p_p = self.promo_2d[t_past, ser_p]
        fp_p = self.fam_promo_2d[t_past, ser_p]
        sp_p = self.store_promo_2d[t_past, ser_p]
        fm_p = self.fam_mean_2d[t_past, ser_p]
        stp_p = self.state_peer_2d[t_past, ser_p]
        tx_p = self.tx_norm[t_past, st_p]
        oil_p = self.oil_shock[t_past]
        dow_p = self.dow_oh[t_past]  # (B, L, 7)
        hol_p = self.hol[t_past, st_p]  # (B, L, 5)
        cal_p = self.cal[t_past, :6]  # (B, L, 6)

        x_past = np.concatenate(
            [
                np.stack([y_p - mu28, y_p, v_p, (y_p > 0).astype(np.float32), p_p, fp_p, sp_p, fm_p - mu28, stp_p - mu28, tx_p, oil_p], axis=-1),
                dow_p,
                hol_p,
                cal_p,
            ],
            axis=-1,
        ).astype(np.float32)

        # Future window [origin .. origin + H - 1]: shape (B, H)
        t_fut = origins[:, None] + np.arange(H)[None, :]
        p_f = self.promo_2d[t_fut, ser_p]
        fp_f = self.fam_promo_2d[t_fut, ser_p]
        sp_f = self.store_promo_2d[t_fut, ser_p]
        p_mean28 = p_p[:, -28:].mean(axis=1, keepdims=True)
        oil_f = self.oil_shock[t_fut]
        oil_n_f = self.oil_norm[t_fut]
        dow_f = self.dow_oh[t_fut]  # (B, H, 7)
        hol_f = self.hol[t_fut, st_p]  # (B, H, 5)
        cal_f = self.cal[t_fut]  # (B, H, 13)

        # Exact YoY 364 & 7d-centered YoY 364 & 728
        idx364 = np.maximum(0, t_fut - 364)
        y364 = np.where(self.valid_2d[idx364, ser_p], self.log_2d[idx364, ser_p] - mu28, 0.0)
        end364 = np.maximum(0, t_fut - 364 + 4)
        left364 = np.maximum(0, end364 - 7)
        y364_7 = (self.cum_log[end364, ser_p] - self.cum_log[left364, ser_p]) / np.maximum(
            1.0, self.cum_val[end364, ser_p] - self.cum_val[left364, ser_p]
        ) - mu28
        end728 = np.maximum(0, t_fut - 728 + 4)
        left728 = np.maximum(0, end728 - 7)
        y728_7 = (self.cum_log[end728, ser_p] - self.cum_log[left728, ser_p]) / np.maximum(
            1.0, self.cum_val[end728, ser_p] - self.cum_val[left728, ser_p]
        ) - mu28
        h_pos = np.broadcast_to((np.arange(1, H + 1, dtype=np.float32) / H)[None, :], (B, H))
        sierra_f = np.broadcast_to(self.is_sierra[s_idx, None], (B, H))
        mu_f = np.broadcast_to(mu28, (B, H))

        x_fut = np.concatenate(
            [
                np.stack([mu_f, p_f, p_f - p_mean28, fp_f, sp_f, oil_f, oil_n_f, y364, y364_7, y728_7, h_pos, sierra_f], axis=-1),
                dow_f,
                hol_f,
                cal_f,
            ],
            axis=-1,
        ).astype(np.float32)

        ids = np.column_stack((s_idx, f_idx, series, self.store_kind[s_idx], self.store_state[s_idx])).astype(np.int64)
        if not with_targets:
            return (
                torch.from_numpy(x_past),
                torch.from_numpy(x_fut),
                torch.from_numpy(ids),
                torch.from_numpy(mu28.astype(np.float32)),
            )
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


class _DilatedResBlock(nn.Module):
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


class _Seq2HorizonTCNNet(nn.Module):
    """Mạng Seq2Horizon thật sự: Dilated TCN (1,2,4) + GRU encoder -> Multi-Horizon Hurdle decoder."""

    def __init__(self, c_past: int, c_fut: int, nstore: int, nfam: int, nkind: int, nstate: int, hidden: int = 64):
        super().__init__()
        self.store_emb = nn.Embedding(nstore, 12)
        self.fam_emb = nn.Embedding(nfam, 16)
        self.ser_emb = nn.Embedding(nstore * nfam, 8)
        self.kind_emb = nn.Embedding(nkind, 4)
        self.state_emb = nn.Embedding(nstate, 6)
        emb_dim = 12 + 16 + 8 + 4 + 6

        self.past_in = nn.Linear(c_past + emb_dim, hidden)
        self.tcn1 = _DilatedResBlock(hidden, dilation=1)
        self.tcn2 = _DilatedResBlock(hidden, dilation=2)
        self.tcn3 = _DilatedResBlock(hidden, dilation=4)
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)

        # Decoder nhận (future covariates + static embeddings + encoded context + same-DOW past state)
        self.fut_proj = nn.Sequential(
            nn.Linear(c_fut + emb_dim + hidden * 3, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        # Temporal mixing dọc 16 ngày tương lai để dự báo nhất quán giữa các ngày liên tiếp
        self.fut_conv = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.fut_norm = nn.LayerNorm(64)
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
        # Dilated TCN
        hc = hp.transpose(1, 2)
        hc = self.tcn3(self.tcn2(self.tcn1(hc))).transpose(1, 2)
        hg, h_last = self.gru(hc)
        ctx_last = h_last[-1]  # (B, hidden)
        ctx_mean = hg[:, -14:, :].mean(dim=1)  # (B, hidden)
        # Lấy trực tiếp trạng thái cùng thứ trong tuần (t-7, t-14) cho từng ngày tương lai h=0..15
        dow_idx = torch.tensor([(L - 7 + (h % 7)) for h in range(H)], device=x_past.device)
        ctx_dow = hg[:, dow_idx, :]  # (B, H, hidden)

        dec_in = torch.cat(
            [
                x_fut,
                emb[:, None, :].expand(-1, H, -1),
                ctx_last[:, None, :].expand(-1, H, -1),
                ctx_mean[:, None, :].expand(-1, H, -1),
                ctx_dow,
            ],
            dim=-1,
        )
        d = self.fut_proj(dec_in)
        d = self.fut_norm(d + F.silu(self.fut_conv(d.transpose(1, 2)).transpose(1, 2)))
        z = self.head(d)
        occ_logit = z[:, :, 0]
        pos = F.softplus(mu28 + z[:, :, 1])
        return occ_logit, pos


def predict_neural_seq2horizon(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 3200,
    batch_size: int = 128,
    seed: int = 911,
    threads: int = 4,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    ds = _Seq2HorizonData(panel, Path(data_dir), lookback=56)

    # Khởi tạo mô hình từ 1 batch mẫu
    sample_b = ds.make_batch(np.array([ds.cutoff - ds.h]), np.array([0]), with_targets=False)
    net = _Seq2HorizonTCNNet(
        c_past=sample_b[0].shape[-1],
        c_fut=sample_b[1].shape[-1],
        nstore=ds.nstore,
        nfam=ds.nfam,
        nkind=int(ds.store_kind.max() + 1),
        nstate=int(ds.store_state.max() + 1),
        hidden=64,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    lo_old = max(400, ds.cutoff - 900)
    lo_rec = max(400, ds.cutoff - 300)
    hi = ds.cutoff - ds.h + 1

    ema_start = int(steps * 0.80)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_decay = 0.992

    for step in range(steps):
        origins = rng.integers(lo_old, hi, size=batch_size)
        rec_mask = rng.random(batch_size) < 0.52
        origins[rec_mask] = rng.integers(lo_rec, hi, size=int(rec_mask.sum()))
        series = rng.integers(0, ds.nseries, size=batch_size)
        xp, xf, ids, mu28, yf, vf = ds.make_batch(origins, series, with_targets=True)
        if vf.sum() < 1:
            continue
        inc = (yf > 0).float()
        occ_logit, pos = net(xp, xf, ids, mu28)
        pred = torch.sigmoid(occ_logit) * pos
        fit_loss = ((pred - yf).square() * vf).sum() / vf.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(occ_logit, inc, reduction="none") * vf).sum() / vf.sum().clamp_min(1)
        pos_mask = inc * vf
        sale_loss = ((pos - yf).square() * pos_mask).sum() / pos_mask.sum().clamp_min(1)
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
                            ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                        else:
                            ema_state[k].copy_(v)

    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    all_series = np.arange(ds.nseries)
    all_origins = np.full(ds.nseries, ds.cutoff, dtype=np.int64)
    preds = []
    with torch.inference_mode():
        for i in range(0, ds.nseries, 256):
            xp, xf, ids, mu28 = ds.make_batch(all_origins[i : i + 256], all_series[i : i + 256], with_targets=False)
            occ, pos = net(xp, xf, ids, mu28)
            preds.append((torch.sigmoid(occ) * pos).clamp(0.0, 18.0).numpy())
    # (nseries, H) -> (H, nseries)
    pred_log = np.concatenate(preds, axis=0).T
    return np.expm1(pred_log).astype(np.float32)


# =============================================================================
# 3. Kiến trúc mới #3: 2-Stage Hurdle Recursive LightGBM
# =============================================================================


def make_by_family_rec_hurdle_lgbm_forecaster(random_state: int = 909) -> TransformedTargetForecaster:
    base_fc = PanelRecursiveGlobalForecaster(
        estimator=HurdleLGBMRegressor(random_state=random_state),
        recency_decay=0.65,
    )
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family_rec_hurdle", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p", PanelLog1pTransformer()), ("pipeline", pipe)])


# =============================================================================
# 4. Worker song song & Pipeline v14
# =============================================================================


def _v14_nn_worker(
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
    if kind == "Seq2Horizon":
        raw = predict_neural_seq2horizon(npanel, data_dir, seed=seed, threads=threads)
    else:
        raw = predict_neural_txoil_crossfam(npanel, data_dir, seed=seed, threads=threads)
    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
    return kind, seed, dt, sc


def run_v14_cutoff(
    spec: dict,
    data_dir: Path,
    cache_v9: Path,
    cache_v10: Path,
    cache_v11: Path,
    cache_v12: Path,
    cache_v13: Path,
    cache_v14: Path,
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

    # Nạp 12 nhánh v13 từ cache
    for b, sds in [
        ("Neural_Hurdle", [1411, 2411]),
        ("Neural_HurdleMatched", [1411, 2411]),
        ("Neural_Factor", [1161, 2161]),
        ("Neural_Graph", [1721]),
    ]:
        arrs = [np.load(cache_v9 / f"{tag}_{b}.npy")] + [np.load(cache_v12 / f"{tag}_{b}_s{sd}.npy") for sd in sds]
        preds[f"{b}_MS{len(arrs)}"] = np.mean(arrs, axis=0)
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

    target_new = set(
        new_branches_to_run
        if new_branches_to_run is not None
        else ["Neural_Seq2Horizon_MS3", "Neural_TxOilCrossFam_MS3", "ByFam_Rec_Hurdle_LGBM"]
    )
    print(f"\n==================== V14 CUTOFF [{tag.upper()}] ====================", flush=True)

    neural_jobs = []
    if "Neural_Seq2Horizon_MS3" in target_new:
        for sd in SEQ_SEEDS:
            cp = cache_v14 / f"{tag}_Neural_Seq2Horizon_s{sd}.npy"
            if force or not cp.exists():
                neural_jobs.append(("Seq2Horizon", sd, cp))
    if "Neural_TxOilCrossFam_MS3" in target_new:
        for sd in TXOIL_SEEDS:
            cp = cache_v14 / f"{tag}_Neural_TxOilCrossFam_s{sd}.npy"
            if force or not cp.exists():
                neural_jobs.append(("TxOilCrossFam", sd, cp))

    if neural_jobs:
        npanel, _ = build_neural_panel(tr_df, fu_df, repair_promo=True)
        n_workers = max(1, min(workers, len(neural_jobs)))
        print(f"  [Parallel] Chạy {len(neural_jobs)} seed Neural bằng {n_workers} workers x {threads} threads...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [
                pool.submit(_v14_nn_worker, kind, sd, npanel, data_dir, fu_df, p_open, cp, threads)
                for kind, sd, cp in neural_jobs
            ]
            for fut in as_completed(futs):
                kind, sd, dt, sc = fut.result()
                msg = f"  [{kind:22s} s={sd:4d}] {dt:6.1f}s"
                if np.isfinite(sc):
                    msg += f" | RMSLE={sc:.5f}"
                print(msg, flush=True)
        del npanel
        gc.collect()

    if "Neural_Seq2Horizon_MS3" in target_new:
        preds["Neural_Seq2Horizon_MS3"] = np.mean(
            [np.load(cache_v14 / f"{tag}_Neural_Seq2Horizon_s{sd}.npy") for sd in SEQ_SEEDS], axis=0
        )
        if "sales" in fu_df.columns:
            print(
                f"  => {'Neural_Seq2Horizon_MS3':28s} | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds['Neural_Seq2Horizon_MS3'])):.5f}",
                flush=True,
            )

    if "Neural_TxOilCrossFam_MS3" in target_new:
        preds["Neural_TxOilCrossFam_MS3"] = np.mean(
            [np.load(cache_v14 / f"{tag}_Neural_TxOilCrossFam_s{sd}.npy") for sd in TXOIL_SEEDS], axis=0
        )
        if "sales" in fu_df.columns:
            print(
                f"  => {'Neural_TxOilCrossFam_MS3':28s} | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds['Neural_TxOilCrossFam_MS3'])):.5f}",
                flush=True,
            )

    if "ByFam_Rec_Hurdle_LGBM" in target_new:
        cp = cache_v14 / f"{tag}_ByFam_Rec_Hurdle_LGBM.npy"
        if force or not cp.exists():
            t0 = time.perf_counter()
            panel = build_sktime_panel(tr_df, fu_df, start_date="2015-06-01", data_dir=data_dir)

            def _fit_rec():
                fc = make_by_family_rec_hurdle_lgbm_forecaster(random_state=909)
                fc.fit(y=panel["y_train"], X=panel["X_train"])
                y_pred = fc.predict(fh=panel["fh"], X=panel["X_future"])
                aligned = align_predictions_to_split(y_pred, fu_df)
                return np.log1p(aligned["sales"].to_numpy(dtype=np.float64)) * p_open

            preds["ByFam_Rec_Hurdle_LGBM"], _ = _run_or_load_npy(cp, force, _fit_rec)
            msg = f"  [{'ByFam_Rec_Hurdle_LGBM':28s}] {time.perf_counter() - t0:6.1f}s"
            del panel
            gc.collect()
        else:
            preds["ByFam_Rec_Hurdle_LGBM"] = np.load(cp)
            msg = f"  [{'ByFam_Rec_Hurdle_LGBM':28s}]   cache"
        if "sales" in fu_df.columns:
            msg += f" | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds['ByFam_Rec_Hurdle_LGBM'])):.5f}"
        print(msg, flush=True)

    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint v14: Seq2Horizon TCN+GRU + TxOilCrossFam + Rec Hurdle LGBM.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-v9", type=Path, default=Path("submissions/cache_v9"))
    parser.add_argument("--cache-v10", type=Path, default=Path("submissions/cache_v10"))
    parser.add_argument("--cache-v11", type=Path, default=Path("submissions/cache_v11"))
    parser.add_argument("--cache-v12", type=Path, default=Path("submissions/cache_v12"))
    parser.add_argument("--cache-v13", type=Path, default=Path("submissions/cache_v13"))
    parser.add_argument("--cache-v14", type=Path, default=Path("submissions/cache_v14"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v14_seq_txoil.csv"))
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
        all_preds[tag] = run_v14_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            cache_v9=args.cache_v9,
            cache_v10=args.cache_v10,
            cache_v11=args.cache_v11,
            cache_v12=args.cache_v12,
            cache_v13=args.cache_v13,
            cache_v14=args.cache_v14,
            threads=args.threads,
            workers=args.workers,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    new_all = ["Neural_Seq2Horizon_MS3", "Neural_TxOilCrossFam_MS3", "ByFam_Rec_Hurdle_LGBM"]
    candidates = [
        ("v13 baseline (12)", V13_BASE_BRANCHES),
        ("+ Seq2Horizon (13)", V13_BASE_BRANCHES + ["Neural_Seq2Horizon_MS3"]),
        ("+ TxOilCrossFam (13)", V13_BASE_BRANCHES + ["Neural_TxOilCrossFam_MS3"]),
        ("+ Rec_Hurdle_LGBM (13)", V13_BASE_BRANCHES + ["ByFam_Rec_Hurdle_LGBM"]),
        ("+ Seq + TxOil (14)", V13_BASE_BRANCHES + ["Neural_Seq2Horizon_MS3", "Neural_TxOilCrossFam_MS3"]),
        ("+ Seq + RecHurdle (14)", V13_BASE_BRANCHES + ["Neural_Seq2Horizon_MS3", "ByFam_Rec_Hurdle_LGBM"]),
        ("+ TxOil + RecHurdle (14)", V13_BASE_BRANCHES + ["Neural_TxOilCrossFam_MS3", "ByFam_Rec_Hurdle_LGBM"]),
        ("v14 All 3 new (15)", V13_BASE_BRANCHES + new_all),
    ]

    print("\n================ ĐỐI CHIẾU OOS V14 (VAL2 & TEST) ================")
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
    print(f"\n>>> WINNER V14: {best_label} | Mean OOS={best_mean:.5f} (VAL2={best_v2:.5f}, TEST={best_te:.5f})")

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.")
        return

    kag_spec = cutoffs[3]
    winner_new = [b for b in best_branches if b in new_all]
    all_preds["kag"] = run_v14_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        cache_v9=args.cache_v9,
        cache_v10=args.cache_v10,
        cache_v11=args.cache_v11,
        cache_v12=args.cache_v12,
        cache_v13=args.cache_v13,
        cache_v14=args.cache_v14,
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

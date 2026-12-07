"""Sprint v13: Đột phá kiến trúc nhắm thẳng vào nhóm ngành hàng lỗi cao nhất (35% tổng MSE).

Tái sử dụng toàn bộ cache nền của `v9`, `v10`, `v11`, `v12` và bổ sung 3 kiến trúc trực giao mới:
1. `Neural_CrossFamilyHurdle_MS3` (PyTorch, 3 seeds):
   - Bổ sung đặc trưng đồng đẳng theo **bang (`state` / vùng Sierra)** và YoY theo bang (`364d`, `728d`)
     vào `_RetailHurdleHistory` (giải quyết điểm mù vùng Sierra ở `SCHOOL AND OFFICE SUPPLIES`).
   - Thêm khối **Cross-Family Multi-Head Self-Attention** (4 heads) giữa 33 ngành hàng trong cùng 1 cửa hàng-ngày
     (trực giao với `_FamilyGraphNet` vốn attention theo trục 54 cửa hàng).
2. `Neural_StoreDecomp_MS3` (PyTorch, 3 seeds):
   - Kiến trúc phân rã cấp cửa hàng (**Store-Level Decomposition**): dự báo đồng thời
     mức nền trung bình toàn cửa hàng (`store_mean`) và độ lệch của 33 ngành (zero-centered) + cổng Hurdle.
3. `ByFam_Direct_Hurdle_LGBM` (sktime + LightGBM 2 tầng):
   - Tách 2 tầng `LGBMClassifier(sales > 0) * LGBMRegressor(sales | sales > 0)` theo 3 chặng Direct
     `(1..4, 5..10, 11..16)` cho các ngành bán thưa (`zero_rate >= 1.5%`, như `SCHOOL`, `HARDWARE`, `LADIESWEAR`, `LINGERIE`).

Đánh giá OOS chặt chẽ bằng bộ trộn Robust (tách `SCHOOL AND OFFICE SUPPLIES` khỏi `w_global`, `l2=0.03`)
so trực tiếp với kỷ lục `v12 Robust` (`VAL2=0.38141`, `TEST=0.37896`, `Mean=0.38019`, Kaggle `0.36735`).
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
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sktime.forecasting.compose import ForecastingPipeline, TransformedTargetForecaster
from torch import nn
from torch.nn import functional as F

from src.features import PanelLog1pTransformer, build_sktime_panel
from src.metrics import rmsle
from src.models import (
    PanelByFamilyForecaster,
    PanelMultiHorizonDirectForecaster,
    _make_datetime_transformer,
    align_predictions_to_split,
)
from src.neural_models import (
    NeuralPanelData,
    _cumulative,
    _RetailHurdleHistory,
    align_panel_predictions,
    build_neural_panel,
)
from train_v9 import _run_or_load_npy, build_cutoffs
from train_v10 import _opt_simplex

SIERRA_STATES = {
    "Pichincha",
    "Azuay",
    "Tungurahua",
    "Imbabura",
    "Chimborazo",
    "Cotopaxi",
    "Bolivar",
    "Loja",
    "Carchi",
    "Cañar",
}

V12_BASE_BRANCHES = [
    "Neural_Hurdle_MS3",
    "Neural_HurdleMatched_MS3",
    "Neural_Factor_MS3",
    "Neural_Graph_MS2",
    "ByFam_Unscaled_LGBM",
    "ByFam_Scaled_XGB",
    "ByFam_Scaled_LGBM_4Y",
    "Global_Direct_LGBM",
    "ByFam_Direct_LGBM",
]

CROSS_FAM_SEEDS = [311, 1311, 2311]
STORE_DECOMP_SEEDS = [611, 1611, 2611]


# =============================================================================
# 1. State-Aware + Sierra Peer History (bổ sung cho _RetailHurdleHistory)
# =============================================================================


class _StateAwareHurdleHistory(_RetailHurdleHistory):
    """Mở rộng `_RetailHurdleHistory(matched=True)` thêm đồng đẳng theo `state` (Sierra vs Coast) và YoY bang."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path):
        super().__init__(panel, data_dir, matched=True)
        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.store_state = pd.Categorical(meta["state"]).codes.copy().astype(np.int64)
        self.is_sierra = meta["state"].isin(SIERRA_STATES).to_numpy(dtype=np.float32)

        state_daily, state_week, state_promo = [], [], []
        for st in sorted(set(self.store_state)):
            sub = self.store_state == st
            mean_log = self.log[:, sub].sum(axis=1) / np.maximum(1.0, self.valid[:, sub].sum(axis=1))
            state_daily.append(_cumulative(mean_log))
            state_week.append(_cumulative(mean_log, 7))
            state_promo.append(self.schedule[:, sub].mean(axis=1))
        self.state_daily = np.stack(state_daily)
        self.state_week = np.stack(state_week)
        self.state_promo = np.stack(state_promo)

    def features(self, origin: np.ndarray, target: np.ndarray, store: np.ndarray):
        x, cal, ids = super().features(origin, target, store)
        weekday_end = origin + (target - origin) % 7
        st = self.store_state[store]
        st_mu = (self.state_daily[st, origin] - self.state_daily[st, np.maximum(origin - 28, 0)]) / 28.0
        st_wk = (self.state_week[st, weekday_end] - self.state_week[st, np.maximum(weekday_end - 56, 0)]) / 8.0
        p = self.schedule[target, store]
        st_p = self.state_promo[st, target]

        extra = [st_mu, st_wk - st_mu, st_p - p]
        for age in (364, 728):
            for width in (7, 21):
                end = np.maximum(target - age + width // 2 + 1, 0)
                st_ly = (self.state_daily[st, end] - self.state_daily[st, np.maximum(end - width, 0)]) / width
                extra.append(st_ly - st_mu)
        sierra_col = np.broadcast_to(self.is_sierra[store, None], st_mu.shape)
        extra.append(sierra_col)

        x_aug = np.concatenate((x, np.stack(extra, axis=-1)), axis=-1).astype("float32")
        ids_aug = np.column_stack((ids, st))
        return x_aug, cal, ids_aug


# =============================================================================
# 2. Kiến trúc mới #1: Cross-Family Multi-Head Attention Hurdle Network
# =============================================================================


class _CrossFamilyHurdleNet(nn.Module):
    """Mạng Hurdle có Multi-Head Self-Attention giữa 33 ngành hàng trong cùng cửa hàng-ngày."""

    def __init__(self, hist: _StateAwareHurdleHistory, nfeat: int, ncal: int, d_model: int = 64):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.register_buffer("family_ids", torch.arange(f))
        self.register_buffer("staple", torch.from_numpy(hist.staple))
        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 6)
        self.store = nn.Embedding(s, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)

        self.context = nn.Sequential(
            nn.Linear(ncal + 12 + 6 + 4 + 4 + 6 + 4 * f, 96),
            nn.SiLU(),
            nn.Linear(96, d_model),
        )
        self.traffic = nn.Linear(d_model, 1)
        self.local = nn.Sequential(nn.Linear(nfeat + 22, 96), nn.SiLU(), nn.Linear(96, d_model))

        # Cross-Family Self-Attention (Pre-LN Transformer block across the 33 families)
        self.attn_norm = nn.LayerNorm(d_model)
        self.cross_fam_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.05, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 112),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(112, d_model),
        )
        self.family_read = nn.Parameter(torch.zeros(f, 2, d_model))
        self.head = nn.Sequential(nn.Linear(d_model + 1, 56), nn.SiLU(), nn.Linear(56, 2))
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x, calendar, ids):
        n, f = x.shape[:2]
        sel = x[:, :, [0, 1, 10, 13]].flatten(1)
        joint = self.context(
            torch.cat(
                (
                    calendar,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
                    self.store_kind(ids[:, 3]),
                    self.state_emb(ids[:, 4]),
                    sel,
                ),
                dim=-1,
            )
        )
        traffic = self.traffic(joint).squeeze(-1)
        f_emb = self.families(self.family_ids).expand(n, -1, -1)
        s_emb = self.series(f * ids[:, 0, None] + self.family_ids)
        h = self.local(torch.cat((x, f_emb, s_emb), -1)) + joint[:, None, :]

        # Attention giữa 33 ngành hàng trong cùng cửa hàng-ngày
        hn = self.attn_norm(h)
        attn_out, _ = self.cross_fam_attn(hn, hn, hn, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(h)

        z = self.skip(x) + self.head(torch.cat((h, traffic[:, None, None].expand(-1, f, 1)), -1))
        z = z + torch.einsum("bfh,fkh->bfk", h, self.family_read)
        return z[:, :, 0], F.softplus(z[:, :, 1]), traffic


def predict_neural_cross_family_hurdle(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 3800,
    samples: int = 90000,
    seed: int = 311,
    threads: int = 6,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _StateAwareHurdleHistory(panel, Path(data_dir))
    x, cal, ids, tgt, valid = hist.sampled_training(rng, samples)
    batch_test = hist.test_features()
    net = _CrossFamilyHurdleNet(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    for _ in range(steps):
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

    net.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(batch_test[0]), 96):
            occ, pos, _ = net(*(v[i : i + 96] for v in batch_test))
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


# =============================================================================
# 3. Kiến trúc mới #2: Store-Level Decomposition Network (Store Mean + Share)
# =============================================================================


class _StoreDecompNet(nn.Module):
    """Phân rã cấp cửa hàng: dự báo mức nền toàn cửa hàng + độ lệch zero-centered từng ngành + cổng Hurdle."""

    def __init__(self, hist: _StateAwareHurdleHistory, nfeat: int, ncal: int):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.register_buffer("family_ids", torch.arange(f))
        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 6)
        self.store = nn.Embedding(s, 14)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.store_kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.state_emb = nn.Embedding(int(hist.store_state.max() + 1), 6)

        # Nhánh cấp cửa hàng (Store Macro Branch)
        self.store_encoder = nn.Sequential(
            nn.Linear(ncal + 14 + 6 + 4 + 4 + 6 + 5 * f, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.store_level_head = nn.Linear(64, 1)

        # Nhánh phân bổ độ lệch ngành hàng (Family Share / Deviation Branch)
        self.local = nn.Sequential(nn.Linear(nfeat + 22, 88), nn.SiLU(), nn.Linear(88, 56))
        self.block = nn.Sequential(nn.LayerNorm(56), nn.Linear(56, 88), nn.SiLU(), nn.Dropout(0.05), nn.Linear(88, 56))
        self.store_proj = nn.Linear(64, 56)
        self.dev_head = nn.Linear(56, 1)
        self.occ_head = nn.Linear(56, 1)
        self.fam_read = nn.Parameter(torch.zeros(f, 2, 56))
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(self, x, calendar, ids):
        n, f = x.shape[:2]
        # Tổng hợp tín hiệu toàn cửa hàng: mu, short_trend, wk8, promo, state_peer_ly
        sel = x[:, :, [0, 1, 10, 13, -4]].flatten(1)
        st_ctx = self.store_encoder(
            torch.cat(
                (
                    calendar,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
                    self.store_kind(ids[:, 3]),
                    self.state_emb(ids[:, 4]),
                    sel,
                ),
                dim=-1,
            )
        )
        # Mức nền cửa hàng = trung bình mu_28 toàn cửa hàng + điều chỉnh macro
        base_store_mean = x[:, :, 0].mean(dim=1)
        store_mean = base_store_mean + self.store_level_head(st_ctx).squeeze(-1)

        f_emb = self.families(self.family_ids).expand(n, -1, -1)
        s_emb = self.series(f * ids[:, 0, None] + self.family_ids)
        h = self.local(torch.cat((x, f_emb, s_emb), -1)) + self.store_proj(st_ctx)[:, None, :]
        h = h + self.block(h)

        fam_adj = torch.einsum("bfh,fkh->bfk", h, self.fam_read)
        sk = self.skip(x)
        # Độ lệch ngành so với mức nền cửa hàng (tự động zero-centered trên trục 33 ngành)
        raw_dev = self.dev_head(h).squeeze(-1) + fam_adj[:, :, 1] + (sk[:, :, 1] - base_store_mean[:, None])
        centered_dev = raw_dev - raw_dev.mean(dim=1, keepdim=True)
        positive = F.softplus(store_mean[:, None] + centered_dev)
        occ_logit = self.occ_head(h).squeeze(-1) + fam_adj[:, :, 0] + sk[:, :, 0]
        return occ_logit, positive, store_mean


def predict_neural_store_decomp(
    panel: NeuralPanelData,
    data_dir: str | Path,
    steps: int = 3800,
    samples: int = 90000,
    seed: int = 611,
    threads: int = 6,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _StateAwareHurdleHistory(panel, Path(data_dir))
    x, cal, ids, tgt, valid = hist.sampled_training(rng, samples)
    batch_test = hist.test_features()
    net = _StoreDecompNet(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    for _ in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv = x[row], tgt[row], valid[row]
        incidence = (yy > 0).float()
        occ_logit, positive, store_mean = net(xx, cal[row], ids[row])
        pred = torch.sigmoid(occ_logit) * positive
        true_store_mean = (yy * vv).sum(dim=1) / vv.sum(dim=1).clamp_min(1)
        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(occ_logit, incidence, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        sale_loss = ((positive - yy).square() * incidence).sum() / incidence.sum().clamp_min(1)
        macro_loss = (store_mean - true_store_mean).square().mean()
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.25 * macro_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sch.step()

    net.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(batch_test[0]), 96):
            occ, pos, _ = net(*(v[i : i + 96] for v in batch_test))
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


# =============================================================================
# 4. Kiến trúc mới #3: 2-Stage Hurdle Direct LightGBM (sktime-compatible)
# =============================================================================


class HurdleLGBMRegressor(BaseEstimator, RegressorMixin):
    """Bộ hồi quy 2 tầng Hurdle LightGBM: P(y > 0) * E[y | y > 0] cho chuỗi bán thưa."""

    def __init__(self, random_state: int = 42, zero_thresh: float = 0.015):
        self.random_state = random_state
        self.zero_thresh = zero_thresh

    def fit(self, X, y, sample_weight=None):
        y_arr = np.asarray(y, dtype=np.float64)
        pos = y_arr > 1e-8
        zero_rate = float((~pos).mean())
        self.use_hurdle_ = bool(zero_rate >= self.zero_thresh and pos.sum() >= 40 and (~pos).sum() >= 25)

        reg_params = dict(
            n_estimators=520,
            learning_rate=0.035,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            min_child_samples=25,
            reg_alpha=0.5,
            reg_lambda=1.5,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        if self.use_hurdle_:
            clf_params = dict(
                n_estimators=320,
                learning_rate=0.04,
                num_leaves=23,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                min_child_samples=25,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=self.random_state + 7,
                n_jobs=-1,
                verbose=-1,
            )
            self.clf_ = LGBMClassifier(**clf_params)
            self.clf_.fit(X, pos.astype(np.int32), sample_weight=sample_weight)
            X_pos = X.loc[pos] if isinstance(X, pd.DataFrame) else X[pos]
            sw_pos = sample_weight[pos] if sample_weight is not None else None
            self.reg_ = LGBMRegressor(**reg_params)
            self.reg_.fit(X_pos, y_arr[pos], sample_weight=sw_pos)
        else:
            self.clf_ = None
            self.reg_ = LGBMRegressor(**reg_params)
            self.reg_.fit(X, y_arr, sample_weight=sample_weight)
        return self

    def predict(self, X):
        mu = np.clip(self.reg_.predict(X), 0.0, None)
        if self.use_hurdle_ and self.clf_ is not None:
            p = self.clf_.predict_proba(X)[:, 1]
            return p * mu
        return mu


def make_by_family_direct_hurdle_lgbm_forecaster(random_state: int = 808) -> TransformedTargetForecaster:
    base_fc = PanelMultiHorizonDirectForecaster(
        estimator=HurdleLGBMRegressor(random_state=random_state),
        bands=((1, 4, 4), (5, 10, 10), (11, 16, 16)),
        recency_decay=0.80,
    )
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family_direct_hurdle", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p", PanelLog1pTransformer()), ("pipeline", pipe)])


# =============================================================================
# 5. Pipeline chạy v13 + Robust Blend Evaluation
# =============================================================================


def _train_nn_seed_worker(
    kind: str,
    seed: int,
    npanel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    cp: Path,
    threads: int,
) -> tuple[str, int, float, float]:
    """Worker độc lập chạy 1 seed PyTorch (tận dụng đa tiến trình Windows: workers x threads = 16)."""
    t0 = time.perf_counter()
    if kind == "CrossFamilyHurdle":
        raw = predict_neural_cross_family_hurdle(npanel, data_dir, seed=seed, threads=threads)
    else:
        raw = predict_neural_store_decomp(npanel, data_dir, seed=seed, threads=threads)
    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
    return kind, seed, dt, sc


def run_v13_cutoff(
    spec: dict,
    data_dir: Path,
    cache_v9: Path,
    cache_v10: Path,
    cache_v11: Path,
    cache_v12: Path,
    cache_v13: Path,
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

    # Nạp 9 nhánh nền v12 Robust từ cache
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

    target_new = set(
        new_branches_to_run
        if new_branches_to_run is not None
        else ["Neural_CrossFamilyHurdle_MS3", "Neural_StoreDecomp_MS3", "ByFam_Direct_Hurdle_LGBM"]
    )

    print(f"\n==================== V13 CUTOFF [{tag.upper()}] ====================", flush=True)

    # Nhóm Neural mới
    neural_jobs = []
    if "Neural_CrossFamilyHurdle_MS3" in target_new:
        for sd in CROSS_FAM_SEEDS:
            cp = cache_v13 / f"{tag}_Neural_CrossFamilyHurdle_s{sd}.npy"
            if force or not cp.exists():
                neural_jobs.append(("CrossFamilyHurdle", sd, cp))
    if "Neural_StoreDecomp_MS3" in target_new:
        for sd in STORE_DECOMP_SEEDS:
            cp = cache_v13 / f"{tag}_Neural_StoreDecomp_s{sd}.npy"
            if force or not cp.exists():
                neural_jobs.append(("StoreDecomp", sd, cp))

    if neural_jobs:
        npanel, _ = build_neural_panel(tr_df, fu_df, repair_promo=True)
        n_workers = max(1, min(workers, len(neural_jobs)))
        if n_workers > 1:
            print(f"  [Parallel] Chạy {len(neural_jobs)} seed Neural bằng {n_workers} workers x {threads} threads...", flush=True)
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futs = [
                    pool.submit(_train_nn_seed_worker, kind, sd, npanel, data_dir, fu_df, p_open, cp, threads)
                    for kind, sd, cp in neural_jobs
                ]
                for fut in as_completed(futs):
                    kind, sd, dt, sc = fut.result()
                    msg = f"  [{kind:24s} s={sd:4d}] {dt:6.1f}s"
                    if np.isfinite(sc):
                        msg += f" | RMSLE={sc:.5f}"
                    print(msg, flush=True)
        else:
            for kind, sd, cp in neural_jobs:
                kind, sd, dt, sc = _train_nn_seed_worker(kind, sd, npanel, data_dir, fu_df, p_open, cp, threads)
                msg = f"  [{kind:24s} s={sd:4d}] {dt:6.1f}s"
                if np.isfinite(sc):
                    msg += f" | RMSLE={sc:.5f}"
                print(msg, flush=True)
        del npanel
        gc.collect()

    if "Neural_CrossFamilyHurdle_MS3" in target_new:
        arrs = [np.load(cache_v13 / f"{tag}_Neural_CrossFamilyHurdle_s{sd}.npy") for sd in CROSS_FAM_SEEDS]
        preds["Neural_CrossFamilyHurdle_MS3"] = np.mean(arrs, axis=0)
        if "sales" in fu_df.columns:
            sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds["Neural_CrossFamilyHurdle_MS3"]))
            print(f"  => {'Neural_CrossFamilyHurdle_MS3':30s} | RMSLE={sc:.5f}", flush=True)

    if "Neural_StoreDecomp_MS3" in target_new:
        arrs = [np.load(cache_v13 / f"{tag}_Neural_StoreDecomp_s{sd}.npy") for sd in STORE_DECOMP_SEEDS]
        preds["Neural_StoreDecomp_MS3"] = np.mean(arrs, axis=0)
        if "sales" in fu_df.columns:
            sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds["Neural_StoreDecomp_MS3"]))
            print(f"  => {'Neural_StoreDecomp_MS3':30s} | RMSLE={sc:.5f}", flush=True)

    # Nhánh 2-Stage Hurdle Direct LGBM
    if "ByFam_Direct_Hurdle_LGBM" in target_new:
        cp = cache_v13 / f"{tag}_ByFam_Direct_Hurdle_LGBM.npy"
        if force or not cp.exists():
            t0 = time.perf_counter()
            panel = build_sktime_panel(tr_df, fu_df, start_date="2015-06-01", data_dir=data_dir)

            def _fit_hlgbm():
                fc = make_by_family_direct_hurdle_lgbm_forecaster(random_state=808)
                fc.fit(y=panel["y_train"], X=panel["X_train"])
                y_pred = fc.predict(fh=panel["fh"], X=panel["X_future"])
                aligned = align_predictions_to_split(y_pred, fu_df)
                return np.log1p(aligned["sales"].to_numpy(dtype=np.float64)) * p_open

            preds["ByFam_Direct_Hurdle_LGBM"], _ = _run_or_load_npy(cp, force, _fit_hlgbm)
            msg = f"  [{'ByFam_Direct_Hurdle_LGBM':30s}] {time.perf_counter() - t0:6.1f}s"
            del panel
            gc.collect()
        else:
            preds["ByFam_Direct_Hurdle_LGBM"] = np.load(cp)
            msg = f"  [{'ByFam_Direct_Hurdle_LGBM':30s}]   cache"
        if "sales" in fu_df.columns:
            msg += f" | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds['ByFam_Direct_Hurdle_LGBM'])):.5f}"
        print(msg, flush=True)

    return preds


def fit_eval_robust(
    branches: list[str],
    oof_preds: list[dict[str, np.ndarray]],
    oof_dfs: list[pd.DataFrame],
    eval_preds: dict[str, np.ndarray],
    eval_df: pd.DataFrame,
    l2_g: float = 0.03,
    l2_f: float = 0.03,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Tối ưu trọng số Robust: tách `SCHOOL AND OFFICE SUPPLIES` khỏi prior toàn cục `w_global`."""
    M_tr = np.hstack([np.vstack([p[b] for b in branches]) for p in oof_preds])
    y_tr = np.concatenate([np.log1p(df["sales"].to_numpy(dtype=np.float64)) for df in oof_dfs])
    fam_tr = np.concatenate([df["family"].astype(str).to_numpy() for df in oof_dfs])

    # Prior cân bằng theo họ kiến trúc (Neural ~60%, GBDT ~40%)
    neural_bs = [b for b in branches if b.startswith("Neural_")]
    gbdt_bs = [b for b in branches if not b.startswith("Neural_")]
    prior = np.array(
        [0.60 / len(neural_bs) if b.startswith("Neural_") else 0.40 / len(gbdt_bs) for b in branches],
        dtype=np.float64,
    )

    g_mask = fam_tr != "SCHOOL AND OFFICE SUPPLIES"
    wg = _opt_simplex(M_tr[:, g_mask], y_tr[g_mask], prior, l2=l2_g)
    wf: dict[str, np.ndarray] = {}
    for fam in sorted(np.unique(fam_tr)):
        m = fam_tr == fam
        lf = 0.002 if fam == "SCHOOL AND OFFICE SUPPLIES" else l2_f
        wf[fam] = _opt_simplex(M_tr[:, m], y_tr[m], wg, l2=lf)

    M_ev = np.vstack([eval_preds[b] for b in branches])
    fam_ev = eval_df["family"].astype(str).to_numpy()
    out = np.zeros(len(fam_ev), dtype=np.float64)
    for fam in np.unique(fam_ev):
        m = fam_ev == fam
        out[m] = wf.get(fam, wg) @ M_ev[:, m]
    pred_sales = np.clip(np.expm1(out), 0.0, None)
    score = rmsle(eval_df["sales"].to_numpy(), pred_sales) if "sales" in eval_df.columns else float("nan")
    return score, pred_sales, wg, wf


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint v13: CrossFamilyHurdle + StoreDecomp + 2-Stage Hurdle LGBM.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-v9", type=Path, default=Path("submissions/cache_v9"))
    parser.add_argument("--cache-v10", type=Path, default=Path("submissions/cache_v10"))
    parser.add_argument("--cache-v11", type=Path, default=Path("submissions/cache_v11"))
    parser.add_argument("--cache-v12", type=Path, default=Path("submissions/cache_v12"))
    parser.add_argument("--cache-v13", type=Path, default=Path("submissions/cache_v13"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v13_breakthrough.csv"))
    parser.add_argument("--threads", type=int, default=4, help="Số luồng PyTorch trên mỗi worker (mặc định: 4).")
    parser.add_argument("--workers", type=int, default=4, help="Số worker chạy song song các seed (4x4 = 16 threads).")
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
        all_preds[tag] = run_v13_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            cache_v9=args.cache_v9,
            cache_v10=args.cache_v10,
            cache_v11=args.cache_v11,
            cache_v12=args.cache_v12,
            cache_v13=args.cache_v13,
            threads=args.threads,
            workers=args.workers,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    new_all = ["Neural_CrossFamilyHurdle_MS3", "Neural_StoreDecomp_MS3", "ByFam_Direct_Hurdle_LGBM"]
    candidates = [
        ("v12 Robust baseline (9)", V12_BASE_BRANCHES),
        ("+ CrossFamilyHurdle (10)", V12_BASE_BRANCHES + ["Neural_CrossFamilyHurdle_MS3"]),
        ("+ StoreDecomp (10)", V12_BASE_BRANCHES + ["Neural_StoreDecomp_MS3"]),
        ("+ Hurdle_LGBM (10)", V12_BASE_BRANCHES + ["ByFam_Direct_Hurdle_LGBM"]),
        ("+ CrossFam + StoreDecomp (11)", V12_BASE_BRANCHES + ["Neural_CrossFamilyHurdle_MS3", "Neural_StoreDecomp_MS3"]),
        ("+ CrossFam + Hurdle_LGBM (11)", V12_BASE_BRANCHES + ["Neural_CrossFamilyHurdle_MS3", "ByFam_Direct_Hurdle_LGBM"]),
        ("+ StoreDecomp + Hurdle_LGBM (11)", V12_BASE_BRANCHES + ["Neural_StoreDecomp_MS3", "ByFam_Direct_Hurdle_LGBM"]),
        ("v13 All 3 new (12)", V12_BASE_BRANCHES + new_all),
    ]

    print("\n================ ĐỐI CHIẾU OOS V13 (VAL2 & TEST) ================")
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
        print(f"  {label:36s} | OOS VAL2={s2:.5f} | OOS TEST={st:.5f} | Mean={m:.5f}", flush=True)

    best_mean, best_te, best_label, best_branches, best_v2, _ = min(rows, key=lambda x: x[0])
    print(f"\n>>> WINNER V13: {best_label} | Mean OOS={best_mean:.5f} (VAL2={best_v2:.5f}, TEST={best_te:.5f})")

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.")
        return

    kag_spec = cutoffs[3]
    winner_new = [b for b in best_branches if b in new_all]
    all_preds["kag"] = run_v13_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        cache_v9=args.cache_v9,
        cache_v10=args.cache_v10,
        cache_v11=args.cache_v11,
        cache_v12=args.cache_v12,
        cache_v13=args.cache_v13,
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

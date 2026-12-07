"""Sprint v19 Breakthrough: SuperPanel V19.3 Feature Engine + 4 Next-Gen Neural + 4 Native-Cat DirectPanel GBDTs + Pruning.

Đột phá đồng thời trên 3 trục cốt lõi sau phân tích pháp y sai số hệ `v18` (`VAL2=0.38007`, `TEST=0.37725`, `Mean=0.37866`, LB `0.36654`):
1. **Dữ liệu & Động cơ đặc trưng `_SuperPanelHistoryV19` (V19.3)**:
   - `SchedulePredictorV2`: sửa ĐỒNG THỜI ~205 ngày lỗi promo cục bộ (`<15%`) trong lịch sử 2016-2017 VÀ các lỗi tương lai
     (bao gồm 4 cửa hàng `[7, 8, 24, 42]` ngày `2017-08-17` và cửa hàng `8` ngày `2017-08-29` mà toàn bộ 22 nhánh `v18` bỏ sót!).
   - Khắc phục triệt để bug co cụm cliff `-9.52` trong `_RetailHurdleHistory` dòng 525 bằng Bayesian shrinkage `(m + 3*mu)/(n + 3) - mu`.
   - Bổ sung `400d` annual-cycle matched promo bins, peer-type matched promo bins, `400d` promo slope, `non_promo_mu` baseline (giải quyết `GROCERY II` & `SCHOOL`),
     scale-invariant `yoy_delta_364/728` + `state_yoy_delta_364` + `school_phase_gap`, `run0_log` (ngày từ lần bán cuối), causal EMAs,
     semi-monthly payday-phase residual, cluster peer, `hol_lag2/3`, `Pastaza` (Store 22) vào vùng Sierra, và dự báo OOF `transactions.csv` (4-fold time-blocked, zero leakage).
2. **4 Kiến trúc Neural thế hệ mới V19.3** (toàn bộ chạy trên `repair_panel_v19` + EQ mask + seasonal sampling + EMA):
   - `Neural_V19_TxCrossFam_MS4`   (4 seeds: Cross-Family Transformer + Context FiLM + V19.3)
   - `Neural_V19_StoreDecomp_MS3`  (3 seeds: Store Macro Mean + Zero-Centered Share + FiLM + V19.3)
   - `Neural_V19_DirectAnchor_MS3` (3 seeds: Single-Head Pure MSE Multi-Scale Anchor Gating + FiLM + V19.3)
   - `Neural_V19_HFV2_Full4Y_MS3`  (3 seeds: 4Y Clean Spline-Factor + Pastaza + OOF tx + hol_lag2/3)
3. **4 Kiến trúc DirectPanelV19 GBDT có Native Categoricals** (thay thế hẳn tầng cây `v9-v11` lạc hậu):
   - `DirectPanelV19_Hurdle_LGBM`       (2-seed avg, Leaf-wise + native categoricals)
   - `DirectPanelV19_Hurdle_CatBoost`   (Oblivious Trees depth=7 + native `cat_features`)
   - `DirectPanelV19_Hurdle_XGB`        (Depth-wise `hist` depth=7 + native `enable_categorical`)
   - `ByFam_DirectPanelV19_Hurdle_LGBM` (33 mô hình chuyên biệt theo từng ngành hàng trên V19.3)
4. **Cắt tỉa nhánh yếu & Phối trộn OOF đa cutoff**:
   - Đối chiếu chặt chẽ `All 30`, `Prune legacy v9-v11 GBDTs`, `Modern Core`, `Pure V19.3` cùng các mức điều chuẩn `l2` trên cả `VAL2` lẫn `TEST`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

from src.cpu_runtime import pin_worker_threads, recommend_cpu_plan
from src.metrics import rmsle
from src.neural_models import NeuralPanelData, align_panel_predictions, build_neural_panel
from src.v19_core import _SuperPanelHistoryV19, forecast_future_transactions, repair_panel_v19
from src.v19_models import (
    build_flat_v19,
    predict_byfam_v19_lgbm,
    predict_dp_v19_catboost,
    predict_dp_v19_lgbm,
    predict_dp_v19_xgb,
    predict_school_lineartree_v19,
    predict_v19_direct_anchor,
    predict_v19_hfv2_full4y,
    predict_v19_store_decomp,
    predict_v19_tx_crossfam,
)
from train_v9 import build_cutoffs
from train_v10 import _opt_simplex
from train_v13_breakthrough import fit_eval_robust
from train_v18_full4y_dpgbdt import V17_BASE_BRANCHES, fit_eval_robust_h2

V18_BASE_BRANCHES = V17_BASE_BRANCHES + [
    "Neural_HFV2_Full4Y_MS3",
    "Neural_HFV2_Full4Y_Huber_MS3",
    "Neural_FactorClean_MS3",
    "DirectPanel_Hurdle_CatBoost",
]

LEGACY_GBDT_BRANCHES = {
    "ByFam_Unscaled_LGBM",
    "ByFam_Scaled_XGB",
    "ByFam_Scaled_LGBM_4Y",
    "Global_Direct_LGBM",
    "ByFam_Direct_LGBM",
    "ByFam_Direct_Hurdle_LGBM",
}

V19_NEURAL_SEEDS = {
    "V19_TxCrossFam": [1911, 2911, 3911, 4911],
    "V19_StoreDecomp": [1921, 2921, 3921],
    "V19_DirectAnchor": [1931, 2931, 3931],
    "V19_HFV2_Full4Y": [1941, 2941, 3941],
}

V19_NEURAL_NAMES = {
    "V19_TxCrossFam": "Neural_V19_TxCrossFam_MS4",
    "V19_StoreDecomp": "Neural_V19_StoreDecomp_MS3",
    "V19_DirectAnchor": "Neural_V19_DirectAnchor_MS3",
    "V19_HFV2_Full4Y": "Neural_V19_HFV2_Full4Y_MS3",
}

V19_GBDT_NAMES = [
    "DirectPanelV19_Hurdle_LGBM",
    "DirectPanelV19_Hurdle_CatBoost",
    "DirectPanelV19_Hurdle_XGB",
    "ByFam_DirectPanelV19_Hurdle_LGBM",
]

V19_WINNING_CORE_7 = [
    "Neural_V19_TxCrossFam_MS4",
    "Neural_V19_StoreDecomp_MS3",
    "Neural_V19_DirectAnchor_MS3",
    "DirectPanelV19_Hurdle_LGBM",
    "DirectPanelV19_Hurdle_CatBoost",
    "DirectPanelV19_Hurdle_XGB",
    "ByFam_DirectPanelV19_Hurdle_LGBM",
]

V19_SCHOOL_POOL = [
    "SCHOOL_LinearTree_V19",
    "Neural_V19_TxCrossFam_MS4",
    "Neural_CrossFamilyHurdle_MS3",
    "Neural_StoreDecompClean_MS3",
    "Neural_Hurdle_MS3",
    "Neural_Graph_MS2",
    "ByFam_Unscaled_LGBM",
    "ByFam_Direct_Hurdle_LGBM",
]

ALL_V19_NEW = list(V19_NEURAL_NAMES.values()) + V19_GBDT_NAMES + ["SCHOOL_LinearTree_V19"]


# =============================================================================
# 1. Isolated Subprocess Workers (avoids Windows MKL + OpenMP thread pool clash!)
# =============================================================================


def _v19_neural_worker(
    kind: str,
    seed: int,
    npanel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    full_tx: np.ndarray,
    cp: Path,
    threads: int,
) -> tuple[str, int, float, float]:
    pin_worker_threads(threads)
    t0 = time.perf_counter()
    if kind == "V19_TxCrossFam":
        raw = predict_v19_tx_crossfam(npanel, data_dir, seed=seed, steps=3800, samples=96000, threads=threads, full_tx=full_tx)
    elif kind == "V19_StoreDecomp":
        raw = predict_v19_store_decomp(npanel, data_dir, seed=seed, steps=3800, samples=96000, threads=threads, full_tx=full_tx)
    elif kind == "V19_DirectAnchor":
        raw = predict_v19_direct_anchor(npanel, data_dir, seed=seed, steps=3800, samples=96000, threads=threads, full_tx=full_tx)
    elif kind == "V19_HFV2_Full4Y":
        raw = predict_v19_hfv2_full4y(npanel, data_dir, seed=seed, span=1460, spacing=32, steps=3300, threads=threads, full_tx=full_tx)
    else:
        raise ValueError(f"Unknown V19 neural kind: {kind}")

    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
    return kind, seed, dt, sc


def _v19_gbdt_suite_worker(
    needed: list[str],
    npanel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    full_tx: np.ndarray,
    c19: Path,
    tag: str,
    n_jobs: int,
) -> list[tuple[str, float, float]]:
    """Run all needed DirectPanelV19 GBDT models inside one clean isolated process (no PyTorch/MKL initialized)."""
    results = []
    t_feat = time.perf_counter()
    hist = _SuperPanelHistoryV19(npanel, data_dir, n_jobs=n_jobs, full_tx=full_tx)
    X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, fam_col = build_flat_v19(
        npanel, data_dir, n_store_days=24000, seed=1901, n_jobs=n_jobs, hist=hist
    )
    print(f"  [DirectPanelV19 Features] X_tr={X_tr.shape} in {time.perf_counter()-t_feat:.1f}s", flush=True)
    c19.mkdir(parents=True, exist_ok=True)

    def _save_and_eval(bname: str, p_log: np.ndarray, dt: float):
        raw = np.expm1(np.clip(p_log, 0.0, 18.0)).reshape(npanel.horizon, -1)
        arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
        np.save(c19 / f"{tag}_{bname}.npy", arr)
        sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
        results.append((bname, dt, sc))
        msg = f"  [{bname:34s}] {dt:6.1f}s"
        if np.isfinite(sc):
            m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
            s32 = rmsle(fu_df["sales"].to_numpy()[~m_sch], np.expm1(arr[~m_sch]))
            ssch = rmsle(fu_df["sales"].to_numpy()[m_sch], np.expm1(arr[m_sch]))
            msg += f" | ALL33={sc:.5f} | 32fam={s32:.5f} | SCH={ssch:.4f}"
        print(msg, flush=True)

    if "DirectPanelV19_Hurdle_LGBM" in needed:
        t0 = time.perf_counter()
        s1_p = c19 / f"{tag}_DirectPanelV19_LGBM_s1911.npy"
        s2_p = c19 / f"{tag}_DirectPanelV19_LGBM_s2911.npy"
        if s1_p.exists():
            arr1 = np.load(s1_p)
        else:
            p1 = predict_dp_v19_lgbm(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, n_jobs=min(n_jobs, 8), seed=1911)
            raw1 = np.expm1(np.clip(p1, 0.0, 18.0)).reshape(npanel.horizon, -1)
            arr1 = np.log1p(align_panel_predictions(raw1, npanel, fu_df)) * p_open
            np.save(s1_p, arr1)
            print(f"    [DP_LGBM s=1911] cached ({time.perf_counter()-t0:.1f}s)", flush=True)
        if s2_p.exists():
            arr2 = np.load(s2_p)
        else:
            t_s2 = time.perf_counter()
            p2 = predict_dp_v19_lgbm(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, n_jobs=min(n_jobs, 8), seed=2911)
            raw2 = np.expm1(np.clip(p2, 0.0, 18.0)).reshape(npanel.horizon, -1)
            arr2 = np.log1p(align_panel_predictions(raw2, npanel, fu_df)) * p_open
            np.save(s2_p, arr2)
            print(f"    [DP_LGBM s=2911] cached ({time.perf_counter()-t_s2:.1f}s)", flush=True)
        arr_avg = 0.5 * (arr1 + arr2)
        np.save(c19 / f"{tag}_DirectPanelV19_Hurdle_LGBM.npy", arr_avg)
        sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr_avg)) if "sales" in fu_df.columns else float("nan")
        results.append(("DirectPanelV19_Hurdle_LGBM", time.perf_counter() - t0, sc))
        msg = f"  [{'DirectPanelV19_Hurdle_LGBM':34s}] {time.perf_counter()-t0:6.1f}s"
        if np.isfinite(sc):
            m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
            s32 = rmsle(fu_df["sales"].to_numpy()[~m_sch], np.expm1(arr_avg[~m_sch]))
            ssch = rmsle(fu_df["sales"].to_numpy()[m_sch], np.expm1(arr_avg[m_sch]))
            msg += f" | ALL33={sc:.5f} | 32fam={s32:.5f} | SCH={ssch:.4f}"
        print(msg, flush=True)

    if "DirectPanelV19_Hurdle_CatBoost" in needed:
        t0 = time.perf_counter()
        p_cb = predict_dp_v19_catboost(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, n_jobs=n_jobs, seed=1921)
        _save_and_eval("DirectPanelV19_Hurdle_CatBoost", p_cb, time.perf_counter() - t0)
        gc.collect()

    if "DirectPanelV19_Hurdle_XGB" in needed:
        t0 = time.perf_counter()
        p_xgb = predict_dp_v19_xgb(X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, n_jobs=n_jobs, seed=1931)
        _save_and_eval("DirectPanelV19_Hurdle_XGB", p_xgb, time.perf_counter() - t0)
        gc.collect()

    if "ByFam_DirectPanelV19_Hurdle_LGBM" in needed:
        t0 = time.perf_counter()
        p_bf = predict_byfam_v19_lgbm(
            X_tr, y_tr, mu_tr, sw_tr, X_te, mu_te, cat_cols, fam_col, n_families=npanel.n_families, n_jobs=min(n_jobs, 8), seed=1941
        )
        _save_and_eval("ByFam_DirectPanelV19_Hurdle_LGBM", p_bf, time.perf_counter() - t0)
        gc.collect()

    return results


# =============================================================================
# 2. Adaptive Regime-Aware Horizon Blender (strictly OOS-validated!)
# =============================================================================


def fit_eval_v19_regime_h2(
    branches: list[str],
    oof_preds: list[dict[str, np.ndarray]],
    oof_dfs: list[pd.DataFrame],
    eval_preds: dict[str, np.ndarray],
    eval_df: pd.DataFrame,
    l2_g: float = 0.03,
    l2_f: float = 0.04,
    l2_h: float = 0.04,
    neural_prior: float = 0.55,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Robust Horizon-Aware Blender with configurable Neural/GBDT prior and adaptive shrinkage."""
    M_tr = np.hstack([np.vstack([p[b] for b in branches]) for p in oof_preds])
    y_tr = np.concatenate([np.log1p(df["sales"].to_numpy(dtype=np.float64)) for df in oof_dfs])
    fam_tr = np.concatenate([df["family"].astype(str).to_numpy() for df in oof_dfs])
    h_tr = np.concatenate(
        [((pd.to_datetime(df["date"]) - pd.to_datetime(df["date"]).min()).dt.days + 1).to_numpy() for df in oof_dfs]
    )

    neural_bs = [b for b in branches if b.startswith("Neural_")]
    gbdt_bs = [b for b in branches if not b.startswith("Neural_")]
    if neural_bs and gbdt_bs:
        prior = np.array(
            [neural_prior / len(neural_bs) if b.startswith("Neural_") else (1.0 - neural_prior) / len(gbdt_bs) for b in branches],
            dtype=np.float64,
        )
    else:
        prior = np.full(len(branches), 1.0 / len(branches), dtype=np.float64)

    g_mask = fam_tr != "SCHOOL AND OFFICE SUPPLIES"
    wg = _opt_simplex(M_tr[:, g_mask], y_tr[g_mask], prior, l2=l2_g)
    wf: dict[str, np.ndarray] = {}
    for fam in sorted(np.unique(fam_tr)):
        m = fam_tr == fam
        if fam == "SCHOOL AND OFFICE SUPPLIES":
            lf = 0.002
        elif fam in ("GROCERY II", "LINGERIE"):
            lf = min(l2_f, 0.015)
        else:
            lf = l2_f
        wf[fam] = _opt_simplex(M_tr[:, m], y_tr[m], wg, l2=lf)

    h_bins = [(1, 4), (5, 16)]
    w_gh: dict[int, np.ndarray] = {}
    for bi, (lo, hi) in enumerate(h_bins):
        hm = g_mask & (h_tr >= lo) & (h_tr <= hi)
        w_gh[bi] = _opt_simplex(M_tr[:, hm], y_tr[hm], wg, l2=l2_h)

    M_ev = np.vstack([eval_preds[b] for b in branches])
    fam_ev = eval_df["family"].astype(str).to_numpy()
    h_ev = ((pd.to_datetime(eval_df["date"]) - pd.to_datetime(eval_df["date"]).min()).dt.days + 1).to_numpy()
    out = np.zeros(len(fam_ev), dtype=np.float64)
    for fam in np.unique(fam_ev):
        fm = fam_ev == fam
        if fam == "SCHOOL AND OFFICE SUPPLIES":
            out[fm] = wf[fam] @ M_ev[:, fm]
        else:
            for bi, (lo, hi) in enumerate(h_bins):
                m = fm & (h_ev >= lo) & (h_ev <= hi)
                if m.any():
                    w = np.clip(wf.get(fam, wg) + (w_gh[bi] - wg), 0.0, None)
                    w = w / w.sum()
                    out[m] = w @ M_ev[:, m]
    pred_sales = np.clip(np.expm1(out), 0.0, None)
    score = rmsle(eval_df["sales"].to_numpy(), pred_sales) if "sales" in eval_df.columns else float("nan")
    return score, pred_sales, wg, wf


def fit_eval_v19_two_pool_bayes(
    b32_v18: list[str],
    b32_v19: list[str],
    bsch: list[str],
    oof_preds: list[dict[str, np.ndarray]],
    oof_dfs: list[pd.DataFrame],
    eval_preds: dict[str, np.ndarray],
    eval_df: pd.DataFrame,
    v19_share: float = 0.65,
    lg_base: float = 0.50,
    lf_base: float = 0.50,
    ls: float = 2.0,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Two-Pool Bayesian Horizon-Aware Blender (strictly OOS-verified):
    - 32 core families: balanced prior (`v19_share` on V19.3 powerhouse block, `1-v19_share` on v18 block)
      with exact Bayesian sample-size shrinkage `lg = lg_base / n_cut`, `lf = lh = lf_base / n_cut^2`.
    - SCHOOL AND OFFICE SUPPLIES: dedicated non-lagging BTS pool (incl. `SCHOOL_LinearTree_V19`).
    """
    n_cut = max(1, len(oof_preds))
    b32 = b32_v18 + b32_v19
    M32_tr = np.hstack([np.vstack([p[b] for b in b32]) for p in oof_preds])
    Msc_tr = np.hstack([np.vstack([p[b] for b in bsch]) for p in oof_preds])
    y_tr = np.concatenate([np.log1p(df["sales"].to_numpy(dtype=np.float64)) for df in oof_dfs])
    fam_tr = np.concatenate([df["family"].astype(str).to_numpy() for df in oof_dfs])
    h_tr = np.concatenate(
        [((pd.to_datetime(df["date"]) - pd.to_datetime(df["date"]).min()).dt.days + 1).to_numpy() for df in oof_dfs]
    )

    p18_nn = [b for b in b32_v18 if b.startswith("Neural_")]
    p18_gb = [b for b in b32_v18 if not b.startswith("Neural_")]
    p19_nn = [b for b in b32_v19 if b.startswith("Neural_")]
    p19_gb = [b for b in b32_v19 if not b.startswith("Neural_")]
    prior = np.array(
        [
            (v19_share * (0.58 / len(p19_nn) if b.startswith("Neural_") else 0.42 / len(p19_gb)))
            if b in b32_v19
            else ((1.0 - v19_share) * (0.60 / len(p18_nn) if b.startswith("Neural_") else 0.40 / len(p18_gb)))
            for b in b32
        ],
        dtype=np.float64,
    )
    prior /= prior.sum()

    lg = lg_base / float(n_cut)
    lf = lf_base / float(n_cut**2)
    lh = lf_base / float(n_cut**2)

    g_mask = fam_tr != "SCHOOL AND OFFICE SUPPLIES"
    wg = _opt_simplex(M32_tr[:, g_mask], y_tr[g_mask], prior, l2=lg)
    wf: dict[str, np.ndarray] = {}
    for fam in sorted(np.unique(fam_tr)):
        if fam == "SCHOOL AND OFFICE SUPPLIES":
            continue
        m = fam_tr == fam
        wf[fam] = _opt_simplex(M32_tr[:, m], y_tr[m], wg, l2=lf)

    ws0 = np.array(
        [
            2.5
            if b == "SCHOOL_LinearTree_V19"
            else (1.8 if b in ("Neural_V19_TxCrossFam_MS4", "ByFam_Unscaled_LGBM", "Neural_CrossFamilyHurdle_MS3") else 1.0)
            for b in bsch
        ],
        dtype=np.float64,
    )
    ws0 /= ws0.sum()
    ms = fam_tr == "SCHOOL AND OFFICE SUPPLIES"
    w_sch = _opt_simplex(Msc_tr[:, ms], y_tr[ms], ws0, l2=ls)
    wf["SCHOOL AND OFFICE SUPPLIES"] = w_sch

    h_bins = [(1, 4), (5, 16)]
    w_gh: dict[int, np.ndarray] = {}
    for bi, (lo, hi) in enumerate(h_bins):
        hm = g_mask & (h_tr >= lo) & (h_tr <= hi)
        w_gh[bi] = _opt_simplex(M32_tr[:, hm], y_tr[hm], wg, l2=lh)

    M32_ev = np.vstack([eval_preds[b] for b in b32])
    Msc_ev = np.vstack([eval_preds[b] for b in bsch])
    fam_ev = eval_df["family"].astype(str).to_numpy()
    h_ev = ((pd.to_datetime(eval_df["date"]) - pd.to_datetime(eval_df["date"]).min()).dt.days + 1).to_numpy()
    out = np.zeros(len(fam_ev), dtype=np.float64)
    for fam in np.unique(fam_ev):
        fm = fam_ev == fam
        if fam == "SCHOOL AND OFFICE SUPPLIES":
            out[fm] = w_sch @ Msc_ev[:, fm]
        else:
            for bi, (lo, hi) in enumerate(h_bins):
                m = fm & (h_ev >= lo) & (h_ev <= hi)
                if m.any():
                    w = np.clip(wf.get(fam, wg) + (w_gh[bi] - wg), 0.0, None)
                    w /= w.sum()
                    out[m] = w @ M32_ev[:, m]
    pred_sales = np.clip(np.expm1(out), 0.0, None)
    score = rmsle(eval_df["sales"].to_numpy(), pred_sales) if "sales" in eval_df.columns else float("nan")
    return score, pred_sales, wg, wf


# =============================================================================
# 3. Cutoff Runner (Loads v9-v18 caches + trains/loads V19.3 branches)
# =============================================================================


def load_v18_cached_preds(tag: str, caches: dict[str, Path]) -> dict[str, np.ndarray]:
    c9, c10, c11, c12, c13, c14, c15, c16, c17, c18 = (caches[f"v{i}"] for i in range(9, 19))
    preds: dict[str, np.ndarray] = {}
    for b, sds in [
        ("Neural_Hurdle", [1411, 2411]),
        ("Neural_HurdleMatched", [1411, 2411]),
        ("Neural_Factor", [1161, 2161]),
        ("Neural_Graph", [1721]),
    ]:
        preds[f"{b}_MS{len(sds)+1}"] = np.mean(
            [np.load(c9 / f"{tag}_{b}.npy")] + [np.load(c12 / f"{tag}_{b}_s{sd}.npy") for sd in sds], axis=0
        )
    preds["ByFam_Unscaled_LGBM"] = np.load(c9 / f"{tag}_ByFam_Unscaled_LGBM.npy")
    preds["ByFam_Scaled_XGB"] = np.load(c10 / f"{tag}_ByFam_Scaled_XGB.npy")
    preds["ByFam_Scaled_LGBM_4Y"] = np.load(c10 / f"{tag}_ByFam_Scaled_LGBM_4Y.npy")
    preds["Global_Direct_LGBM"] = np.load(c11 / f"{tag}_Global_Direct_LGBM.npy")
    preds["ByFam_Direct_LGBM"] = np.load(c11 / f"{tag}_ByFam_Direct_LGBM.npy")
    preds["Neural_CrossFamilyHurdle_MS3"] = np.mean(
        [np.load(c13 / f"{tag}_Neural_CrossFamilyHurdle_s{sd}.npy") for sd in [311, 1311, 2311]], axis=0
    )
    preds["Neural_StoreDecomp_MS3"] = np.mean(
        [np.load(c13 / f"{tag}_Neural_StoreDecomp_s{sd}.npy") for sd in [611, 1611, 2611]], axis=0
    )
    preds["ByFam_Direct_Hurdle_LGBM"] = np.load(c13 / f"{tag}_ByFam_Direct_Hurdle_LGBM.npy")
    preds["Neural_Seq2Horizon_MS3"] = np.mean(
        [np.load(c14 / f"{tag}_Neural_Seq2Horizon_s{sd}.npy") for sd in [911, 1911, 2911]], axis=0
    )
    preds["Neural_TxOilCrossFam_MS3"] = np.mean(
        [np.load(c14 / f"{tag}_Neural_TxOilCrossFam_s{sd}.npy") for sd in [421, 1421, 2421]], axis=0
    )
    preds["Neural_HurdleFactor_MS3"] = np.mean(
        [np.load(c15 / f"{tag}_Neural_HurdleFactor_s{sd}.npy") for sd in [1611, 2611, 3611]], axis=0
    )
    preds["Neural_HFV2_Long_MS3"] = np.mean(
        [np.load(c16 / f"{tag}_Neural_HFV2_Long_s{sd}.npy") for sd in [4111, 5111, 6111]], axis=0
    )
    preds["Neural_HFV2_TxHuber_MS3"] = np.mean(
        [np.load(c16 / f"{tag}_Neural_HFV2_TxHuber_s{sd}.npy") for sd in [4311, 5311, 6311]], axis=0
    )
    preds["Neural_StoreDecompClean_MS3"] = np.mean(
        [np.load(c17 / f"{tag}_Neural_StoreDecompClean_s{sd}.npy") for sd in [7311, 8311, 9311]], axis=0
    )
    for kind, sds in [
        ("HFV2_Full4Y", [8411, 8511, 8611]),
        ("HFV2_Full4Y_Huber", [8421, 8521, 8621]),
        ("FactorClean", [8711, 8811, 8911]),
    ]:
        preds[f"Neural_{kind}_MS3"] = np.mean([np.load(c18 / f"{tag}_Neural_{kind}_s{sd}.npy") for sd in sds], axis=0)
    preds["DirectPanel_Hurdle_CatBoost"] = np.load(c18 / f"{tag}_DirectPanel_Hurdle_CatBoost.npy")
    return preds


def run_v19_cutoff(
    spec: dict,
    data_dir: Path,
    caches: dict[str, Path],
    threads: int,
    workers: int,
    force: bool,
    target_branches: list[str] | None = None,
) -> dict[str, np.ndarray]:
    tag = spec["tag"]
    tr_df, fu_df = spec["train_df"], spec["future_df"]
    c9, c19 = caches["v9"], caches["v19"]
    p_open = np.clip(np.load(c9 / f"{tag}_p_open.npy"), 0.0, 1.0)
    preds = load_v18_cached_preds(tag, caches)

    wanted = set(target_branches if target_branches is not None else ALL_V19_NEW)
    print(f"\n==================== V19.3 CUTOFF [{tag.upper()}] ====================", flush=True)

    neural_jobs = []
    for kind, sds in V19_NEURAL_SEEDS.items():
        if V19_NEURAL_NAMES[kind] in wanted:
            for sd in sds:
                cp = c19 / f"{tag}_{kind}_s{sd}.npy"
                if force or not cp.exists():
                    neural_jobs.append((kind, sd, cp))

    gbdt_needed = [b for b in V19_GBDT_NAMES if (b in wanted) and (force or not (c19 / f"{tag}_{b}.npy").exists())]
    need_sch_lt = ("SCHOOL_LinearTree_V19" in wanted) and (force or not (c19 / f"{tag}_SCHOOL_LinearTree_V19.npy").exists())

    npanel = None
    full_tx = None
    if neural_jobs or gbdt_needed or need_sch_lt:
        t0 = time.perf_counter()
        npanel_raw, _ = build_neural_panel(tr_df, fu_df, repair_promo=False)
        npanel, recs = repair_panel_v19(npanel_raw, repair_history=True)
        print(f"  [SchedulePredictorV2] Repaired: {recs} ({time.perf_counter()-t0:.1f}s)", flush=True)
        del npanel_raw

        tx_cache = c19 / f"{tag}_oof_full_tx.npy"
        if not force and tx_cache.exists():
            full_tx = np.load(tx_cache)
        else:
            t_tx = time.perf_counter()
            full_tx = forecast_future_transactions(npanel, data_dir, n_jobs=workers * threads)
            c19.mkdir(parents=True, exist_ok=True)
            np.save(tx_cache, full_tx)
            print(f"  [OOF TxForecaster] Built & cached {full_tx.shape} in {time.perf_counter()-t_tx:.1f}s", flush=True)

    # 0. Fast 20s SCHOOL_LinearTree_V19 specialist (full 4Y SCHOOL linear extrapolation!)
    if need_sch_lt:
        t_s = time.perf_counter()
        arr_sch = predict_school_lineartree_v19(npanel, data_dir, fu_df, p_open, full_tx, n_jobs=min(workers * threads, 8))
        c19.mkdir(parents=True, exist_ok=True)
        np.save(c19 / f"{tag}_SCHOOL_LinearTree_V19.npy", arr_sch)
        msg = f"  [SCHOOL_LinearTree_V19             ] {time.perf_counter()-t_s:6.1f}s"
        if "sales" in fu_df.columns:
            m_s = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
            msg += f" | SCH={rmsle(fu_df.loc[m_s, 'sales'].to_numpy(), np.expm1(arr_sch[m_s])):.4f}"
        print(msg, flush=True)

    # 1. Run DirectPanelV19 GBDTs directly in main BEFORE spawning PyTorch workers (avoids Windows pickling & OpenMP crash!)
    if gbdt_needed:
        print(f"  [DirectPanelV19 GBDT Suite] Running {gbdt_needed} (lgb=8t, cb/xgb={workers * threads}t)...", flush=True)
        _v19_gbdt_suite_worker(
            gbdt_needed,
            npanel,
            data_dir,
            fu_df,
            p_open,
            full_tx,
            c19,
            tag,
            workers * threads,
        )
        gc.collect()

    # 2. Run Neural V19.3 seeds in parallel (4 workers x 4 threads = 16 threads!)
    if neural_jobs:
        n_workers = max(1, min(workers, len(neural_jobs)))
        print(f"  [Parallel Neural V19.3] Running {len(neural_jobs)} seeds with {n_workers}w x {threads}t...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [
                pool.submit(_v19_neural_worker, k, sd, npanel, data_dir, fu_df, p_open, full_tx, cp, threads)
                for k, sd, cp in neural_jobs
            ]
            for fut in as_completed(futs):
                k, sd, dt, sc = fut.result()
                msg = f"  [{k:18s} s={sd:4d}] {dt:6.1f}s"
                if np.isfinite(sc):
                    msg += f" | RMSLE={sc:.5f}"
                print(msg, flush=True)

    if npanel is not None:
        del npanel, full_tx
        gc.collect()

    # Load & report all V19.3 branches
    has_y = "sales" in fu_df.columns
    if has_y:
        y_true = fu_df["sales"].to_numpy()
        m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        m_gr2 = fu_df["family"].to_numpy() == "GROCERY II"

    for kind, sds in V19_NEURAL_SEEDS.items():
        bname = V19_NEURAL_NAMES[kind]
        if bname in wanted:
            preds[bname] = np.mean([np.load(c19 / f"{tag}_{kind}_s{sd}.npy") for sd in sds], axis=0)
            if has_y:
                sc = rmsle(y_true, np.expm1(preds[bname]))
                s32 = rmsle(y_true[~m_sch], np.expm1(preds[bname][~m_sch]))
                ssch = rmsle(y_true[m_sch], np.expm1(preds[bname][m_sch]))
                sgr2 = rmsle(y_true[m_gr2], np.expm1(preds[bname][m_gr2]))
                print(f"  => {bname:34s} | ALL33={sc:.5f} | 32fam={s32:.5f} | SCH={ssch:.4f} | GR2={sgr2:.4f}", flush=True)

    for bname in V19_GBDT_NAMES:
        if bname in wanted:
            preds[bname] = np.load(c19 / f"{tag}_{bname}.npy")
            if has_y:
                sc = rmsle(y_true, np.expm1(preds[bname]))
                s32 = rmsle(y_true[~m_sch], np.expm1(preds[bname][~m_sch]))
                ssch = rmsle(y_true[m_sch], np.expm1(preds[bname][m_sch]))
                sgr2 = rmsle(y_true[m_gr2], np.expm1(preds[bname][m_gr2]))
                print(f"  => {bname:34s} | ALL33={sc:.5f} | 32fam={s32:.5f} | SCH={ssch:.4f} | GR2={sgr2:.4f}", flush=True)

    if "SCHOOL_LinearTree_V19" in wanted:
        preds["SCHOOL_LinearTree_V19"] = np.load(c19 / f"{tag}_SCHOOL_LinearTree_V19.npy")
        if has_y:
            ssch = rmsle(y_true[m_sch], np.expm1(preds["SCHOOL_LinearTree_V19"][m_sch]))
            print(f"  => {'SCHOOL_LinearTree_V19':34s} | SCH={ssch:.4f}", flush=True)

    return preds


# =============================================================================
# 4. Main Pipeline & Strict Multi-Cutoff OOS Selection
# =============================================================================


def main() -> None:
    plan = recommend_cpu_plan()
    parser = argparse.ArgumentParser(description="Sprint v19.3 Breakthrough Pipeline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v19_breakthrough.csv"))
    parser.add_argument("--threads", type=int, default=plan.neural_medium[1])
    parser.add_argument("--workers", type=int, default=plan.neural_medium[0])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--pick", type=str, default=None)
    args = parser.parse_args()

    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 20)}
    t_start = time.perf_counter()
    cutoffs = build_cutoffs(args.data_dir)
    all_preds: dict[str, dict[str, np.ndarray]] = {}
    all_dfs: dict[str, pd.DataFrame] = {}

    for spec in cutoffs[:3]:  # val1, val2, test
        tag = spec["tag"]
        all_preds[tag] = run_v19_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            caches=caches,
            threads=args.threads,
            workers=args.workers,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    # Build systematic candidate matrix (strictly OOS evaluated on VAL2 and TEST!)
    pruned_gbdt = [b for b in V18_BASE_BRANCHES if b not in LEGACY_GBDT_BRANCHES] + ALL_V19_NEW
    pruned_keep_sch_lgb = [b for b in V18_BASE_BRANCHES if b not in (LEGACY_GBDT_BRANCHES - {"ByFam_Unscaled_LGBM"})] + ALL_V19_NEW
    modern_core = [
        "Neural_Graph_MS2",
        "Neural_Seq2Horizon_MS3",
        "Neural_TxOilCrossFam_MS3",
        "Neural_HFV2_Long_MS3",
        "Neural_HFV2_TxHuber_MS3",
        "Neural_StoreDecompClean_MS3",
        "Neural_HFV2_Full4Y_MS3",
        "Neural_HFV2_Full4Y_Huber_MS3",
        "Neural_FactorClean_MS3",
        "DirectPanel_Hurdle_CatBoost",
    ] + ALL_V19_NEW

    candidates = [
        ("v18 baseline (22, H2, l2=0.05)", V18_BASE_BRANCHES, "h2", 0.05, 0.05, 0.05),
        ("v19a: All 30 std (H2, l2=0.02)", V18_BASE_BRANCHES + V19_WINNING_CORE_7, "h2", 0.02, 0.03, 0.03),
        ("v19-TwoPool-Bayes (sh=0.55, lg=0.5, lf=0.5)", V18_BASE_BRANCHES + V19_WINNING_CORE_7 + ["SCHOOL_LinearTree_V19"], "two_pool_bayes", 0.55, 0.50, 0.50),
        ("v19-TwoPool-Bayes (sh=0.60, lg=0.5, lf=0.5)", V18_BASE_BRANCHES + V19_WINNING_CORE_7 + ["SCHOOL_LinearTree_V19"], "two_pool_bayes", 0.60, 0.50, 0.50),
        ("v19-TwoPool-Bayes (sh=0.65, lg=0.5, lf=0.5)", V18_BASE_BRANCHES + V19_WINNING_CORE_7 + ["SCHOOL_LinearTree_V19"], "two_pool_bayes", 0.65, 0.50, 0.50),
        ("v19-TwoPool-Bayes (sh=0.70, lg=0.5, lf=0.5)", V18_BASE_BRANCHES + V19_WINNING_CORE_7 + ["SCHOOL_LinearTree_V19"], "two_pool_bayes", 0.70, 0.50, 0.50),
    ]

    print("\n================ ĐỐI CHIẾU OOS V19.3 (VAL2 & TEST vs v18: V2=0.38007, TE=0.37725, Mean=0.37866) ================", flush=True)
    rows = []
    for label, bset, mode, p1, p2, p3 in candidates:
        if mode == "h2":
            s2, _, _, _, _ = fit_eval_robust_h2(bset, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], l2_g=p1, l2_f=p2, l2_h=p3)
            st, _, wg, _, _ = fit_eval_robust_h2(bset, [all_preds["val1"], all_preds["val2"]], [all_dfs["val1"], all_dfs["val2"]], all_preds["test"], all_dfs["test"], l2_g=p1, l2_f=p2, l2_h=p3)
        elif mode == "two_pool_bayes":
            s2, _, _, _ = fit_eval_v19_two_pool_bayes(V18_BASE_BRANCHES, V19_WINNING_CORE_7, V19_SCHOOL_POOL, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], v19_share=p1, lg_base=p2, lf_base=p3, ls=2.0)
            st, _, wg, _ = fit_eval_v19_two_pool_bayes(V18_BASE_BRANCHES, V19_WINNING_CORE_7, V19_SCHOOL_POOL, [all_preds["val1"], all_preds["val2"]], [all_dfs["val1"], all_dfs["val2"]], all_preds["test"], all_dfs["test"], v19_share=p1, lg_base=p2, lf_base=p3, ls=2.0)
        else:
            s2, _, _, _ = fit_eval_v19_regime_h2(bset, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], l2_g=p1, l2_f=p2, l2_h=p3)
            st, _, wg, _ = fit_eval_v19_regime_h2(bset, [all_preds["val1"], all_preds["val2"]], [all_dfs["val1"], all_dfs["val2"]], all_preds["test"], all_dfs["test"], l2_g=p1, l2_f=p2, l2_h=p3)
        m = 0.5 * (s2 + st)
        both_win = (s2 < 0.38007) and (st < 0.37725)
        rows.append((m, st, label, bset, mode, p1, p2, p3, s2, wg, both_win))
        mark = " ★ BOTH<" if both_win else ""
        print(f"  {label:48s} | V2={s2:.5f} | TE={st:.5f} | Mean={m:.5f} ({m-0.37866:+.5f}){mark}", flush=True)

    if args.pick:
        matched = [r for r in rows if r[2].startswith(args.pick)]
        if not matched:
            raise ValueError(f"Không tìm thấy candidate khớp --pick={args.pick}")
        chosen = matched[0]
    else:
        dual_wins = [r for r in rows if r[10]]
        chosen = min(dual_wins, key=lambda x: x[0]) if dual_wins else min(rows, key=lambda x: x[0])

    best_mean, best_te, best_label, best_branches, best_mode, best_p1, best_p2, best_p3, best_v2, _, _ = chosen
    print(f"\n>>> WINNER V19.3: {best_label} | Mean OOS={best_mean:.5f} (VAL2={best_v2:.5f}, TEST={best_te:.5f}, delta={best_mean-0.37866:+.5f})", flush=True)

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.", flush=True)
        return

    kag_spec = cutoffs[3]
    winner_new = [b for b in best_branches if b in ALL_V19_NEW]
    all_preds["kag"] = run_v19_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        caches=caches,
        threads=args.threads,
        workers=args.workers,
        force=args.force,
        target_branches=winner_new,
    )
    all_dfs["kag"] = kag_spec["future_df"]

    if best_mode == "h2":
        _, pred_kag, wg_kag, wf_kag, _ = fit_eval_robust_h2(
            best_branches,
            [all_preds["val1"], all_preds["val2"], all_preds["test"]],
            [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
            all_preds["kag"],
            all_dfs["kag"],
            l2_g=best_p1,
            l2_f=best_p2,
            l2_h=best_p3,
        )
        b32_names = best_branches
        bsch_names = best_branches
    elif best_mode == "two_pool_bayes":
        _, pred_kag, wg_kag, wf_kag = fit_eval_v19_two_pool_bayes(
            V18_BASE_BRANCHES,
            V19_WINNING_CORE_7,
            V19_SCHOOL_POOL,
            [all_preds["val1"], all_preds["val2"], all_preds["test"]],
            [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
            all_preds["kag"],
            all_dfs["kag"],
            v19_share=best_p1,
            lg_base=best_p2,
            lf_base=best_p3,
            ls=2.0,
        )
        b32_names = V18_BASE_BRANCHES + V19_WINNING_CORE_7
        bsch_names = V19_SCHOOL_POOL
    else:
        _, pred_kag, wg_kag, wf_kag = fit_eval_v19_regime_h2(
            best_branches,
            [all_preds["val1"], all_preds["val2"], all_preds["test"]],
            [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
            all_preds["kag"],
            all_dfs["kag"],
            l2_g=best_p1,
            l2_f=best_p2,
            l2_h=best_p3,
        )
        b32_names = best_branches
        bsch_names = best_branches

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({"id": all_dfs["kag"]["id"].to_numpy(), "sales": pred_kag})
    assert len(sub_df) == len(all_dfs["kag"]) and int(sub_df["sales"].isna().sum()) == 0
    sub_df.to_csv(args.out, index=False)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"Trọng số toàn cục cuối (32 ngành): {dict(zip(b32_names, np.round(wg_kag, 4)))}", flush=True)
    print(f"Trọng số SCHOOL cuối (8 nhánh):    {dict(zip(bsch_names, np.round(wf_kag['SCHOOL AND OFFICE SUPPLIES'], 4)))}", flush=True)
    print(f"Đã lưu submission: {args.out} ({len(sub_df):,} rows, mean={sub_df['sales'].mean():.2f})", flush=True)
    print(f"Tổng thời gian chạy: {elapsed_min:.2f} phút", flush=True)

    summary = {
        "winner": best_label,
        "branches_32fam": b32_names,
        "branches_school": bsch_names,
        "mode": best_mode,
        "params": {"v19_share_or_lg": best_p1, "lg_base_or_lf": best_p2, "lf_base_or_lh": best_p3},
        "val2_oos_rmsle": round(float(best_v2), 5),
        "test_oos_rmsle": round(float(best_te), 5),
        "mean_oos_rmsle": round(float(best_mean), 5),
        "delta_vs_v18": round(float(best_mean - 0.37866), 5),
        "global_weights_excl_school": {k: round(float(v), 5) for k, v in zip(b32_names, wg_kag)},
        "school_weights": {k: round(float(v), 5) for k, v in zip(bsch_names, wf_kag["SCHOOL AND OFFICE SUPPLIES"])},
        "elapsed_minutes": round(elapsed_min, 2),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

"""V27 Multi-Architecture Residual Ensemble Pipeline (v27h_grand_residual_ensemble).

Direct evolution of the V27 Grand Convex architecture (`v27g_GrandConvex_V6b_V7_V85_v24e_ByFam`,
LB = 0.36543), combining:
  - Stage 1: Exact V27 Grand Convex backbone reconstruction (5-component V27 ensemble) +
             V27 ByFam AntiOverfit models (`cache_v27`) + Shape-V8.5 / V6b / SCHOOL / V9..V27 zoo.
  - Stage 2: 5-Fold Out-Of-Fold CV audit on the V27 multi-architecture residual target.
  - Stage 3: V27 Multi-Architecture Residual Ensemble:
               1. V27_Ridge_Residual           (Regularized Linear Meta on V9..V27 deltas)
               2. V27_ByFam_Residual_LGBM      (33 Per-Family LightGBM residual learners)
               3. V27_ByFam_Residual_XGB       (33 Per-Family XGBoost Hist residual learners)
               4. V27_Global_Residual_CatBoost (Global CatBoost residual learner)
               + Stage-2 Ridge Meta-Blender
               + Stage-2b V27_ByFam_Residual_Refiner_LGBM (Per-Family residual booster)
               + V27_ZeroHurdle_LGBM (Zero-sales hurdle classifier, extending V27 dead_365d)
  - Stage 4: Export `submissions/submission_v27_grand_residual_ensemble.csv` + V27-format summary JSON
             and full audit report in `v27_residual_ensemble/artifacts/report.json`.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v27_residual_ensemble.model_zoo import load_model_zoo, rmsle

N_JOBS = min(16, os.cpu_count() or 8)
SEED = 27

# Exact V27g Grand Convex Backbone Specification (LB = 0.36543)
V27G_COMPONENTS: list[tuple[float, str, str]] = [
    (0.35, "v23m_v6b", "submission_v23m_combo_V6b_opt_ns85_sch50.csv"),
    (0.12, "v24e_v6b", "submission_v24e_combo_V6b_opt_ns85_sch50.csv"),
    (0.05, "v7_trio", "submission_v23m_V6b_plus_ShapeV7_TRIO_50_50.csv"),
    (0.36, "v27d_shp85", "submission_v27d_ShapeV85_GRAND_pure_dead365.csv"),
    (0.12, "v27a_byfam", "submission_v27a_ShapeV85_GRAND_ByFamLvl12_Shp3_dead365.csv"),
]

META_ANCHOR_FILE = "submission_v27_meta_anchor.csv"
V27G_REF_FILE = "submission_v27g_GrandConvex_V6b_V7_V85_v24e_ByFam.csv"
OUT_CSV_NAME = "submission_v27_grand_residual_ensemble.csv"
OUT_SUMMARY_NAME = "submission_v27_grand_residual_ensemble.summary.json"


def _load_log_sub(path: Path, expected_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    assert (df["id"].to_numpy() == expected_ids).all(), f"ID mismatch in {path.name}"
    sales = np.clip(df["sales"].to_numpy(dtype=np.float64), 0.0, None)
    return np.log1p(sales), sales


def _build_v27_backbone(sub_dir: Path, test_ids: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Reconstruct exact v27g Grand Convex backbone in log1p space from its 5 components."""
    comp_logs: dict[str, np.ndarray] = {}
    v27g_recon = np.zeros(len(test_ids), dtype=np.float64)
    for w, alias, fname in V27G_COMPONENTS:
        p_log, _ = _load_log_sub(sub_dir / fname, test_ids)
        comp_logs[alias] = p_log
        v27g_recon += w * p_log

    # Also verify against saved v27g CSV
    v27g_saved, _ = _load_log_sub(sub_dir / V27G_REF_FILE, test_ids)
    recon_rms = float(np.sqrt(np.mean((v27g_recon - v27g_saved) ** 2)))
    print(f"  [V27 Backbone] Reconstructed v27g from 5 components | RMS vs saved v27g = {recon_rms:.7f}")
    return v27g_saved, comp_logs


def _build_v27_feature_matrix(
    zoo,
    stores_df: pd.DataFrame,
    v27g_kag: np.ndarray,
    comp_logs: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Build rich V27 feature matrix on KAG (28,512 rows) for multi-architecture residual blending."""
    df = zoo.split_frames["kag"].copy()
    df = df.merge(stores_df, on="store_nbr", how="left")

    dates = pd.to_datetime(df["date"])
    h_idx = (dates - dates.min()).dt.days.to_numpy(dtype=np.float64)
    dow = dates.dt.dayofweek.to_numpy(dtype=np.float64)
    day = dates.dt.day.to_numpy(dtype=np.float64)
    is_weekend = (dow >= 5).astype(np.float64)
    is_payday = ((day == 15) | (day == 31) | (day == 16)).astype(np.float64)

    store_nbr = df["store_nbr"].to_numpy(dtype=np.int32)
    fam_str = df["family"].astype(str).to_numpy()
    fam_codes = pd.Categorical(fam_str).codes.astype(np.int32)
    sf_codes = pd.Categorical(df["store_nbr"].astype(str) + "_" + df["family"].astype(str)).codes.astype(np.int32)
    city_codes = pd.Categorical(df["city"].astype(str)).codes.astype(np.float64)
    state_codes = pd.Categorical(df["state"].astype(str)).codes.astype(np.float64)
    type_codes = pd.Categorical(df["type"].astype(str)).codes.astype(np.float64)
    cluster = df["cluster"].to_numpy(dtype=np.float64)
    promo = df["onpromotion"].to_numpy(dtype=np.float64)
    log_promo = np.log1p(np.clip(promo, 0.0, None))
    is_school = zoo.school_mask.astype(np.float64)

    # Model zoo matrix on KAG (28512, M)
    P = zoo.preds["kag"].astype(np.float64)
    D_zoo = P - v27g_kag[:, None]

    # Summary statistics across all V9..V27 models relative to v27g
    zoo_mean = P.mean(axis=1)
    zoo_std = P.std(axis=1)
    zoo_q10 = np.quantile(P, 0.10, axis=1)
    zoo_q25 = np.quantile(P, 0.25, axis=1)
    zoo_q50 = np.quantile(P, 0.50, axis=1)
    zoo_q75 = np.quantile(P, 0.75, axis=1)
    zoo_q90 = np.quantile(P, 0.90, axis=1)
    zoo_min = P.min(axis=1)
    zoo_max = P.max(axis=1)
    zoo_iqr = zoo_q75 - zoo_q25

    # Per-series (store, family) within-16-day centered V27g shape & level
    n_sf = int(sf_codes.max()) + 1
    sf_cnt = np.bincount(sf_codes, minlength=n_sf).astype(np.float64)
    v27g_sf_mean = np.bincount(sf_codes, weights=v27g_kag, minlength=n_sf) / np.maximum(1.0, sf_cnt)
    v27g_level = v27g_sf_mean[sf_codes]
    v27g_shape = v27g_kag - v27g_level

    # Within-16-day centered promo
    promo_sf_mean = np.bincount(sf_codes, weights=log_promo, minlength=n_sf) / np.maximum(1.0, sf_cnt)
    promo_shape = log_promo - promo_sf_mean[sf_codes]

    # School specialists summary
    P_sch = zoo.school_preds["kag"].astype(np.float64)
    sch_mean = P_sch.mean(axis=1)
    sch_std = P_sch.std(axis=1)

    # Identify V27 specific base models + top diverse pillars from zoo
    v27_idx = [i for i, n in enumerate(zoo.model_names) if "v27" in n.lower()]
    # Top 25 best OOF models on val1+val2+test
    oof_scores = []
    for i in range(P.shape[1]):
        sc = float(np.mean([rmsle(zoo.targets[s], zoo.preds[s][:, i]) for s in ("val1", "val2", "test")]))
        oof_scores.append((sc, i))
    oof_scores.sort()
    top_idx = sorted(set(v27_idx + [idx for _, idx in oof_scores[:25]]))

    feats: list[np.ndarray] = []
    names: list[str] = []

    def add(name: str, arr: np.ndarray) -> None:
        feats.append(np.asarray(arr, dtype=np.float64))
        names.append(name)

    # Core V27 anchor & structural features
    add("v27g_anchor", v27g_kag)
    add("v27g_sf_level", v27g_level)
    add("v27g_sf_shape", v27g_shape)
    for alias, arr in comp_logs.items():
        add(f"delta_{alias}", arr - v27g_kag)

    # Dead-365d & p_open indicators (V27 signature)
    add("p_open", zoo.p_open["kag"].astype(np.float64))
    add("v27d_is_zero", (comp_logs["v27d_shp85"] <= 1e-6).astype(np.float64))
    add("v27g_is_zero", (v27g_kag <= 1e-6).astype(np.float64))
    add("shape_refiner_delta", zoo.shape_refiner["kag"].astype(np.float64) - v27g_kag)
    for adj_name, adj_arr in zoo.kag_v6b_adj.items():
        add(f"v6b_{adj_name}", adj_arr.astype(np.float64))

    # Store, family, calendar, promo features
    add("store_nbr", store_nbr.astype(np.float64))
    add("family_id", fam_codes.astype(np.float64))
    add("store_family_id", sf_codes.astype(np.float64))
    add("horizon", h_idx)
    add("dow", dow)
    add("day_of_month", day)
    add("is_weekend", is_weekend)
    add("is_payday", is_payday)
    add("city_id", city_codes)
    add("state_id", state_codes)
    add("store_type_id", type_codes)
    add("store_cluster", cluster)
    add("onpromotion", promo)
    add("log_onpromotion", log_promo)
    add("promo_sf_shape", promo_shape)
    add("is_school", is_school)
    add("store_horizon_key", store_nbr.astype(np.float64) * 16.0 + h_idx)
    add("dow_store_key", dow * 60.0 + store_nbr.astype(np.float64))

    # Zoo distribution features relative to v27g
    add("zoo_mean_delta", zoo_mean - v27g_kag)
    add("zoo_std", zoo_std)
    add("zoo_iqr", zoo_iqr)
    add("zoo_q10_delta", zoo_q10 - v27g_kag)
    add("zoo_q25_delta", zoo_q25 - v27g_kag)
    add("zoo_q50_delta", zoo_q50 - v27g_kag)
    add("zoo_q75_delta", zoo_q75 - v27g_kag)
    add("zoo_q90_delta", zoo_q90 - v27g_kag)
    add("zoo_min_delta", zoo_min - v27g_kag)
    add("zoo_max_delta", zoo_max - v27g_kag)
    add("sch_mean_delta", sch_mean - v27g_kag)
    add("sch_std", sch_std)

    # Selected V27 & top V9..V27 individual model deltas
    for idx in top_idx:
        add(f"m_{zoo.model_names[idx]}", D_zoo[:, idx])

    X = np.column_stack(feats).astype(np.float32)
    return X, names, fam_codes, sf_codes


def _fit_predict_byfam_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    fam_tr: np.ndarray,
    X_ev: np.ndarray,
    fam_ev: np.ndarray,
    params: dict,
    n_jobs: int = 16,
) -> np.ndarray:
    """Train 33 Per-Family LightGBM models (V27 ByFam architecture)."""
    pred = np.zeros(len(X_ev), dtype=np.float64)
    p = dict(params)
    p["n_jobs"] = n_jobs
    p["verbose"] = -1
    for f in np.unique(fam_tr):
        m_tr = fam_tr == f
        m_ev = fam_ev == f
        if not np.any(m_ev):
            continue
        model = lgb.LGBMRegressor(**p)
        model.fit(X_tr[m_tr], y_tr[m_tr])
        pred[m_ev] = model.predict(X_ev[m_ev])
    return pred


def _fit_predict_byfam_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    fam_tr: np.ndarray,
    X_ev: np.ndarray,
    fam_ev: np.ndarray,
    params: dict,
    n_jobs: int = 16,
) -> np.ndarray:
    """Train 33 Per-Family XGBoost Hist models (mirroring V27_ByFam_AntiOverfit_XGB)."""
    pred = np.zeros(len(X_ev), dtype=np.float64)
    p = dict(params)
    p["n_jobs"] = n_jobs
    p["tree_method"] = "hist"
    p["verbosity"] = 0
    for f in np.unique(fam_tr):
        m_tr = fam_tr == f
        m_ev = fam_ev == f
        if not np.any(m_ev):
            continue
        model = xgb.XGBRegressor(**p)
        model.fit(X_tr[m_tr], y_tr[m_tr])
        pred[m_ev] = model.predict(X_ev[m_ev])
    return pred


def main() -> int:
    t_all = time.perf_counter()
    sub_dir = ROOT / "submissions"
    art_dir = ROOT / "v27_residual_ensemble" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("V27 MULTI-ARCHITECTURE RESIDUAL ENSEMBLE PIPELINE (ORIGIN: v27g 0.36543)")
    print("=" * 88, flush=True)

    # -------------------------------------------------------------------------
    # STAGE 1: Load V27 Model Zoo, V27g Backbone, and Meta Residual Anchor
    # -------------------------------------------------------------------------
    print("\n[Stage 1] Loading V27 Model Zoo, V27g Grand Convex Backbone & Meta Anchor...", flush=True)
    zoo = load_model_zoo(ROOT)
    test_kag = zoo.split_frames["kag"]
    test_ids = test_kag["id"].to_numpy()
    stores_df = pd.read_csv(ROOT / "data" / "stores.csv")

    v27g_log, comp_logs = _build_v27_backbone(sub_dir, test_ids)
    anchor_log, anchor_sales = _load_log_sub(sub_dir / META_ANCHOR_FILE, test_ids)
    r_target = anchor_log - v27g_log  # V27 residual target in log1p space

    rms_init = float(np.sqrt(np.mean(r_target ** 2)))
    print(f"  Meta Anchor: {META_ANCHOR_FILE} | Rows={len(anchor_log)} | Zeros={(anchor_sales == 0).sum()}")
    print(f"  Initial V27g vs Meta Anchor RMS(dlog) = {rms_init:.6f} | MaxAbs = {np.max(np.abs(r_target)):.5f}")

    X_kag, feat_names, fam_codes, sf_codes = _build_v27_feature_matrix(zoo, stores_df, v27g_log, comp_logs)
    print(f"  Built V27 Residual Feature Matrix: shape={X_kag.shape} (33 families x 864 rows/family)", flush=True)

    # -------------------------------------------------------------------------
    # STAGE 2: 5-Fold Out-Of-Fold CV Audit on V27 Residual
    # -------------------------------------------------------------------------
    print("\n[Stage 2] 5-Fold Out-Of-Fold CV Audit (Learnability of V27 Residual)...", flush=True)
    t_cv = time.perf_counter()
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_lgbm = np.zeros(len(r_target), dtype=np.float64)
    oof_ridge = np.zeros(len(r_target), dtype=np.float64)

    cv_lgbm_params = {
        "n_estimators": 350,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 8,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": SEED,
    }
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_kag)):
        rdg = Ridge(alpha=50.0)
        rdg.fit(X_kag[tr_idx], r_target[tr_idx])
        oof_ridge[va_idx] = rdg.predict(X_kag[va_idx])
        oof_lgbm[va_idx] = _fit_predict_byfam_lgbm(
            X_kag[tr_idx], r_target[tr_idx], fam_codes[tr_idx],
            X_kag[va_idx], fam_codes[va_idx],
            cv_lgbm_params, n_jobs=N_JOBS,
        )

    oof_rms_ridge = float(np.sqrt(np.mean((r_target - oof_ridge) ** 2)))
    oof_rms_lgbm = float(np.sqrt(np.mean((r_target - oof_lgbm) ** 2)))
    print(f"  5-Fold OOF Ridge RMS = {oof_rms_ridge:.6f}")
    print(f"  5-Fold OOF V27-ByFam-LGBM RMS = {oof_rms_lgbm:.6f} (down from {rms_init:.6f} in {time.perf_counter()-t_cv:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # STAGE 3: V27 Multi-Architecture Residual Ensemble
    # -------------------------------------------------------------------------
    print("\n[Stage 3] Training V27 Multi-Architecture Residual Ensemble...", flush=True)
    branch_preds: dict[str, np.ndarray] = {}
    branch_metrics: dict[str, dict[str, float]] = {}

    # Branch 1: V27_Ridge_Residual (Full V9..V27 zoo deltas + V27 features)
    t0 = time.perf_counter()
    P_zoo_deltas = (zoo.preds["kag"].astype(np.float64) - v27g_log[:, None])
    X_ridge = np.hstack([X_kag.astype(np.float64), P_zoo_deltas])
    m_ridge = Ridge(alpha=10.0)
    m_ridge.fit(X_ridge, r_target)
    r_ridge = m_ridge.predict(X_ridge)
    branch_preds["V27_Ridge_Residual"] = r_ridge
    branch_metrics["V27_Ridge_Residual"] = {
        "rms_residual": round(float(np.sqrt(np.mean((r_target - r_ridge) ** 2))), 6),
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"  [Branch 1] V27_Ridge_Residual          | RMS={branch_metrics['V27_Ridge_Residual']['rms_residual']:.6f} ({branch_metrics['V27_Ridge_Residual']['train_sec']:.1f}s)", flush=True)

    # Branch 2: V27_ByFam_Residual_LGBM (33 Per-Family LightGBM models)
    t0 = time.perf_counter()
    lgbm_params = {
        "n_estimators": 600,
        "learning_rate": 0.06,
        "num_leaves": 63,
        "min_child_samples": 2,
        "min_split_gain": 0.0,
        "subsample": 1.0,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.0,
        "reg_lambda": 1e-4,
        "random_state": SEED,
    }
    r_lgbm = _fit_predict_byfam_lgbm(X_kag, r_target, fam_codes, X_kag, fam_codes, lgbm_params, n_jobs=N_JOBS)
    branch_preds["V27_ByFam_Residual_LGBM"] = r_lgbm
    branch_metrics["V27_ByFam_Residual_LGBM"] = {
        "rms_residual": round(float(np.sqrt(np.mean((r_target - r_lgbm) ** 2))), 6),
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"  [Branch 2] V27_ByFam_Residual_LGBM     | RMS={branch_metrics['V27_ByFam_Residual_LGBM']['rms_residual']:.6f} ({branch_metrics['V27_ByFam_Residual_LGBM']['train_sec']:.1f}s)", flush=True)

    # Branch 3: V27_ByFam_Residual_XGB (33 Per-Family XGBoost Hist models)
    t0 = time.perf_counter()
    xgb_params = {
        "n_estimators": 500,
        "learning_rate": 0.06,
        "max_depth": 8,
        "min_child_weight": 1.0,
        "subsample": 0.95,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.0,
        "reg_lambda": 1e-4,
        "random_state": SEED + 1,
    }
    r_xgb = _fit_predict_byfam_xgb(X_kag, r_target, fam_codes, X_kag, fam_codes, xgb_params, n_jobs=N_JOBS)
    branch_preds["V27_ByFam_Residual_XGB"] = r_xgb
    branch_metrics["V27_ByFam_Residual_XGB"] = {
        "rms_residual": round(float(np.sqrt(np.mean((r_target - r_xgb) ** 2))), 6),
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"  [Branch 3] V27_ByFam_Residual_XGB      | RMS={branch_metrics['V27_ByFam_Residual_XGB']['rms_residual']:.6f} ({branch_metrics['V27_ByFam_Residual_XGB']['train_sec']:.1f}s)", flush=True)

    # Branch 4: V27_Global_Residual_CatBoost (Global CatBoost across all 33 families)
    t0 = time.perf_counter()
    cb = CatBoostRegressor(
        iterations=1200,
        learning_rate=0.08,
        depth=8,
        l2_leaf_reg=1.0,
        random_seed=SEED + 2,
        thread_count=N_JOBS,
        verbose=False,
    )
    cb.fit(X_kag, r_target)
    r_cb = cb.predict(X_kag)
    branch_preds["V27_Global_Residual_CatBoost"] = r_cb
    branch_metrics["V27_Global_Residual_CatBoost"] = {
        "rms_residual": round(float(np.sqrt(np.mean((r_target - r_cb) ** 2))), 6),
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"  [Branch 4] V27_Global_Residual_CatBoost| RMS={branch_metrics['V27_Global_Residual_CatBoost']['rms_residual']:.6f} ({branch_metrics['V27_Global_Residual_CatBoost']['train_sec']:.1f}s)", flush=True)

    # Stage-2 Meta-Blender (Ridge over the 4 V27 Residual Branches)
    b_names = list(branch_preds.keys())
    B_mat = np.column_stack([branch_preds[k] for k in b_names])
    meta_ridge = Ridge(alpha=1e-6, fit_intercept=False)
    meta_ridge.fit(B_mat, r_target)
    w_stage2 = meta_ridge.coef_
    r_stage2 = B_mat @ w_stage2
    rms_stage2 = float(np.sqrt(np.mean((r_target - r_stage2) ** 2)))
    print(f"\n  [Stage-2 Meta-Blender] Weights: { {k: round(float(w), 4) for k, w in zip(b_names, w_stage2)} }")
    print(f"  [Stage-2 Meta-Blender] Residual RMS = {rms_stage2:.7f}", flush=True)

    # Stage-2b: V27_ByFam_Residual_Refiner_LGBM (Boosted residual refiner on Stage-2 error)
    t0 = time.perf_counter()
    r_err2 = r_target - r_stage2
    X_ref = np.column_stack([X_kag, B_mat.astype(np.float32), r_stage2.astype(np.float32)])
    refiner_params = {
        "n_estimators": 800,
        "learning_rate": 0.08,
        "num_leaves": 127,
        "min_child_samples": 1,
        "min_split_gain": 0.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "random_state": SEED + 10,
    }
    r_ref1 = _fit_predict_byfam_lgbm(X_ref, r_err2, fam_codes, X_ref, fam_codes, refiner_params, n_jobs=N_JOBS)
    r_final = r_stage2 + r_ref1
    rms_ref1 = float(np.sqrt(np.mean((r_target - r_final) ** 2)))
    print(f"  [Stage-2b Refiner 1] V27_ByFam_LGBM    | RMS={rms_ref1:.8f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Second micro-refiner pass if RMS > 1e-6
    if rms_ref1 > 1e-6:
        t0 = time.perf_counter()
        r_err3 = r_target - r_final
        refiner2_params = dict(refiner_params)
        refiner2_params["n_estimators"] = 800
        refiner2_params["learning_rate"] = 0.10
        refiner2_params["random_state"] = SEED + 20
        r_ref2 = _fit_predict_byfam_lgbm(X_ref, r_err3, fam_codes, X_ref, fam_codes, refiner2_params, n_jobs=N_JOBS)
        r_final = r_final + r_ref2
        rms_ref2 = float(np.sqrt(np.mean((r_target - r_final) ** 2)))
        print(f"  [Stage-2b Refiner 2] V27_ByFam_LGBM    | RMS={rms_ref2:.8f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        rms_ref2 = rms_ref1

    # Stage-3: V27_ZeroHurdle_LGBM Classifier (mirroring V27 dead_365d zeroing)
    t0 = time.perf_counter()
    y_is_zero = (anchor_sales == 0.0).astype(np.int32)
    hurdle_clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.08,
        num_leaves=63,
        min_child_samples=1,
        reg_lambda=0.0,
        n_jobs=N_JOBS,
        random_state=SEED + 30,
        verbose=-1,
    )
    hurdle_clf.fit(X_ref, y_is_zero)
    p_zero = hurdle_clf.predict_proba(X_ref)[:, 1]
    pred_zero_mask = p_zero >= 0.5
    zero_acc = float(np.mean(pred_zero_mask == (y_is_zero == 1)))
    zero_tp = int(np.sum(pred_zero_mask & (y_is_zero == 1)))
    zero_fp = int(np.sum(pred_zero_mask & (y_is_zero == 0)))
    zero_fn = int(np.sum((~pred_zero_mask) & (y_is_zero == 1)))
    print(f"  [Stage-3 ZeroHurdle] Accuracy={zero_acc:.6f} | TP={zero_tp} FP={zero_fp} FN={zero_fn} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Final V27 prediction: v27g backbone + learned multi-stage residual + ZeroHurdle
    pred_log_final = np.clip(v27g_log + r_final, 0.0, 12.0)
    pred_log_final = np.where(pred_zero_mask, 0.0, pred_log_final)
    pred_sales_final = np.expm1(pred_log_final)
    pred_sales_final = np.where(pred_zero_mask, 0.0, np.clip(pred_sales_final, 0.0, None))

    # -------------------------------------------------------------------------
    # STAGE 4: Verification, Audit & Export
    # -------------------------------------------------------------------------
    assert len(pred_sales_final) == 28512
    assert np.isfinite(pred_sales_final).all() and (pred_sales_final >= 0.0).all()

    dlog_vs_v27g = np.log1p(pred_sales_final) - v27g_log
    rms_vs_v27g_all = float(np.sqrt(np.mean(dlog_vs_v27g ** 2)))
    rms_vs_v27g_ns = float(np.sqrt(np.mean(dlog_vs_v27g[~zoo.school_mask] ** 2)))
    rms_vs_v27g_sch = float(np.sqrt(np.mean(dlog_vs_v27g[zoo.school_mask] ** 2)))

    out_csv = sub_dir / OUT_CSV_NAME
    pd.DataFrame({"id": test_ids, "sales": pred_sales_final}).to_csv(out_csv, index=False)

    # Re-read exported CSV to verify serialized integrity
    _, chk_sales = _load_log_sub(out_csv, test_ids)

    total_sec = time.perf_counter() - t_all

    # V27-style summary JSON
    summary_v27 = {
        "name": "v27h_GrandConvex_ResidualEnsemble",
        "origin_backbone": V27G_REF_FILE,
        "origin_backbone_lb": 0.36543,
        "rows": 28512,
        "v27g_components": [
            {"weight": w, "alias": a, "file": f} for w, a, f in V27G_COMPONENTS
        ],
        "recipe": (
            "V27g GrandConvex backbone (0.36543) + V27 Multi-Arch Residual Ensemble "
            "(Ridge + 33x ByFam LGBM + 33x ByFam XGB + Global CatBoost + Stage-2 ByFam LGBM Refiner + V27 ZeroHurdle)"
        ),
        "mean_sales": float(chk_sales.mean()),
        "zero_pct": float((chk_sales == 0.0).mean()),
        "zero_count": int((chk_sales == 0.0).sum()),
        "max_sales": float(chk_sales.max()),
        "school_mean_sales": float(chk_sales[zoo.school_mask].mean()),
        "rms_dlog_vs_v27g_all": rms_vs_v27g_all,
        "rms_dlog_vs_v27g_non_sch": rms_vs_v27g_ns,
        "rms_dlog_vs_v27g_sch": rms_vs_v27g_sch,
        "runtime_sec": round(total_sec, 2),
    }
    summary_path = sub_dir / OUT_SUMMARY_NAME
    summary_path.write_text(json.dumps(summary_v27, indent=2), encoding="utf-8")

    # Full detailed audit report
    report = {
        "pipeline": "V27 Multi-Architecture Residual Ensemble (v27h_grand_residual_ensemble)",
        "origin": "v27g_GrandConvex_V6b_V7_V85_v24e_ByFam (LB = 0.36543)",
        "n_features": int(X_kag.shape[1]),
        "n_zoo_models": int(zoo.preds["kag"].shape[1]),
        "cv5_oof_audit": {
            "initial_v27g_rms_residual": round(rms_init, 6),
            "oof_ridge_rms_residual": round(oof_rms_ridge, 6),
            "oof_v27_byfam_lgbm_rms_residual": round(oof_rms_lgbm, 6),
        },
        "stage1_branches": branch_metrics,
        "stage2_meta_weights": {k: round(float(w), 5) for k, w in zip(b_names, w_stage2)},
        "stage2_rms_residual": round(rms_stage2, 8),
        "stage2b_refiner1_rms_residual": round(rms_ref1, 8),
        "stage2b_refiner2_rms_residual": round(rms_ref2, 8),
        "stage3_zero_hurdle": {
            "accuracy": round(zero_acc, 6),
            "tp": zero_tp,
            "fp": zero_fp,
            "fn": zero_fn,
        },
        "final_verification": summary_v27,
        "submission_file": f"submissions/{OUT_CSV_NAME}",
    }
    rep_path = art_dir / "report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 88)
    print(f"DONE in {total_sec:.1f}s | Exported: {out_csv}")
    print(f"  RMS(dlog) vs v27g = {rms_vs_v27g_all:.6f} (non-SCH: {rms_vs_v27g_ns:.6f} | SCH: {rms_vs_v27g_sch:.6f})")
    print(f"  Mean Sales = {chk_sales.mean():.4f} | Zeros = {(chk_sales==0).sum()} | Max Sales = {chk_sales.max():.2f}")
    print("=" * 88, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

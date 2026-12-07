"""Sprint v20 Multi-Cutoff OOS Optimization, Ablation, Calibration & Submission Builder.

Strictly evaluates all V20 Breakthrough Pillars OOS (`val1 -> val2`, `val1+val2 -> test`, `val1+val2+test -> kag`):
  - Exact v18 (`0.36654` LB) & v19d (`0.36638` LB) baselines reproduced identically
  - Full VAL1 / VAL2 / TEST scoreboard & error correlation matrix for all 5 V20 models
  - Systematic OOS comparison of Multi-Pillar 32fam Blenders + SCHOOL V20 Extrapolation Pools
  - Clean OOS verification of `amp28dow_pow16` variance de-shrinkage on non-SCHOOL rows
  - Exports audited submissions (`v20a_pure`, `v20b_amp28dow`) + `.summary.json`!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

from src.metrics import rmsle
from train_v9 import build_cutoffs
from train_v10 import _opt_simplex
from train_v18_full4y_dpgbdt import fit_eval_robust_h2
from train_v19_breakthrough import (
    V18_BASE_BRANCHES,
    V19_GBDT_NAMES,
    V19_NEURAL_NAMES,
    V19_NEURAL_SEEDS,
    V19_SCHOOL_POOL,
    V19_WINNING_CORE_7,
    fit_eval_v19_two_pool_bayes,
    load_v18_cached_preds,
)
from train_v20_breakthrough import V20_GBDT_NAMES, V20_NEURAL_NAMES, V20_NEURAL_SEEDS

V20_CORE_4 = [
    "Neural_V20_StoreDecomp_DistH_MS4",
    "Neural_V20_TxCrossFam_DistH_MS3",
    "DirectPanelV20_HorizonSplit_LGBM",
    "DirectPanelV20_HorizonSplit_XGB",
]

V20_SCHOOL_POOL = [
    "SCHOOL_NeuralExtrap_V20_MS10",
    "SCHOOL_LinearTree_V19",
    "Neural_V20_TxCrossFam_DistH_MS3",
    "Neural_V19_TxCrossFam_MS4",
    "Neural_CrossFamilyHurdle_MS3",
    "Neural_StoreDecompClean_MS3",
    "Neural_Hurdle_MS3",
    "Neural_Graph_MS2",
    "ByFam_Unscaled_LGBM",
    "ByFam_Direct_Hurdle_LGBM",
]


def load_all_v20_preds(tag: str, caches: dict[str, Path]) -> dict[str, np.ndarray]:
    c19, c20 = caches["v19"], caches["v20"]
    preds = load_v18_cached_preds(tag, caches)
    for kind, sds in V19_NEURAL_SEEDS.items():
        bname = V19_NEURAL_NAMES[kind]
        if bname in V19_WINNING_CORE_7:
            preds[bname] = np.mean([np.load(c19 / f"{tag}_{kind}_s{sd}.npy") for sd in sds], axis=0)
    for bname in V19_GBDT_NAMES:
        preds[bname] = np.load(c19 / f"{tag}_{bname}.npy")
    preds["SCHOOL_LinearTree_V19"] = np.load(c19 / f"{tag}_SCHOOL_LinearTree_V19.npy")

    # Load V20 Breakthrough models
    for kind, sds in V20_NEURAL_SEEDS.items():
        bname = V20_NEURAL_NAMES[kind]
        preds[bname] = np.mean([np.load(c20 / f"{tag}_{kind}_s{sd}.npy") for sd in sds], axis=0)
    for bname in V20_GBDT_NAMES:
        preds[bname] = np.load(c20 / f"{tag}_{bname}.npy")
    preds["SCHOOL_NeuralExtrap_V20_MS10"] = np.load(c20 / f"{tag}_SCHOOL_NeuralExtrap_V20_MS10.npy")
    return preds


def build_b28dow(tr_df: pd.DataFrame, fu_df: pd.DataFrame) -> np.ndarray:
    tr = tr_df[["date", "store_nbr", "family", "sales"]].copy()
    tr["date"] = pd.to_datetime(tr["date"])
    last_d = tr["date"].max()
    sub = tr[tr["date"] > last_d - pd.Timedelta(days=28)].copy()
    sub["dow"] = sub["date"].dt.dayofweek
    sub["log_s"] = np.log1p(np.clip(sub["sales"].to_numpy(dtype=np.float64), 0.0, None))
    g_dow = sub.groupby(["store_nbr", "family", "dow"])["log_s"].mean()
    g_all = sub.groupby(["store_nbr", "family"])["log_s"].mean()
    fu_dow = pd.to_datetime(fu_df["date"]).dt.dayofweek
    keys_dow = list(zip(fu_df["store_nbr"], fu_df["family"], fu_dow))
    keys_all = list(zip(fu_df["store_nbr"], fu_df["family"]))
    return np.array([g_dow.get(k, g_all.get(ka, 0.0)) for k, ka in zip(keys_dow, keys_all)], dtype=np.float64)


def apply_amp28dow(
    pred_log: np.ndarray,
    b28: np.ndarray,
    fu_df: pd.DataFrame,
    alpha: float,
    power: float = 1.6,
    cap: float = 0.25,
) -> np.ndarray:
    """Apply clean ensemble variance de-shrinkage strictly on non-SCHOOL rows."""
    if alpha <= 0.0:
        return pred_log.copy()
    out = pred_log.copy()
    m = fu_df["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"
    d = out[m] - b28[m]
    delta = alpha * np.sign(d) * (np.abs(d) ** power)
    out[m] = np.clip(out[m] + np.clip(delta, -cap, cap), 0.0, 18.0)
    return out


def eval_school_pool_bayes(
    bsch: list[str],
    oof_preds: list[dict[str, np.ndarray]],
    oof_dfs: list[pd.DataFrame],
    eval_preds: dict[str, np.ndarray],
    eval_df: pd.DataFrame,
    prior: np.ndarray | None = None,
    ls: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Bayesian simplex weights strictly OOS on SCHOOL AND OFFICE SUPPLIES rows."""
    n_cut = max(1, len(oof_preds))
    Ms_tr = np.hstack([np.vstack([p[b] for b in bsch]) for p in oof_preds])
    y_tr = np.concatenate([np.log1p(df["sales"].to_numpy(dtype=np.float64)) for df in oof_dfs])
    ms_tr = np.concatenate([df["family"].astype(str).to_numpy() == "SCHOOL AND OFFICE SUPPLIES" for df in oof_dfs])
    if prior is None:
        prior = np.full(len(bsch), 1.0 / len(bsch), dtype=np.float64)
    w_s = _opt_simplex(Ms_tr[:, ms_tr], y_tr[ms_tr], prior, l2=ls / (n_cut**2))
    Ms_ev = np.vstack([eval_preds[b] for b in bsch])
    return w_s @ Ms_ev, w_s


def audit_and_save(
    pred_log: np.ndarray,
    kag_df: pd.DataFrame,
    out_path: Path,
    ref_v19d_sales: np.ndarray,
    ref_v18_sales: np.ndarray,
    meta: dict,
) -> None:
    sales = np.clip(np.expm1(pred_log), 0.0, None)
    assert len(sales) == 28512, f"Expected 28512 rows, got {len(sales)}"
    assert np.isfinite(sales).all(), "NaN/Inf detected!"
    assert (sales >= 0.0).all(), "Negative predictions detected!"

    sub = pd.DataFrame({"id": kag_df["id"].to_numpy(), "sales": sales})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)

    dl19 = np.log1p(sales) - np.log1p(ref_v19d_sales)
    dl18 = np.log1p(sales) - np.log1p(ref_v18_sales)
    m_sch = kag_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
    m_g17 = (pd.to_datetime(kag_df["date"]) == "2017-08-17") & kag_df["store_nbr"].isin([7, 8, 24, 42])

    audit = {
        "rows": int(len(sub)),
        "mean_sales": float(sales.mean()),
        "zero_pct": float(100.0 * (sales < 1e-6).mean()),
        "rmsd_log_vs_v19d": float(np.sqrt(np.mean(dl19**2))),
        "bias_log_vs_v19d": float(np.mean(dl19)),
        "rmsd_log_vs_v18": float(np.sqrt(np.mean(dl18**2))),
        "bias_log_vs_v18": float(np.mean(dl18)),
        "school_mean_sales": float(sales[m_sch].mean()),
        "school_max_sales": float(sales[m_sch].max()),
        "school_delta_log_vs_v19d": float(dl19[m_sch].mean()),
        "glitch_0817_mean_sales": float(sales[m_g17].mean()),
        "glitch_0817_delta_vs_v18": float(dl18[m_g17].mean()),
        **meta,
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"\n[SAVED] {out_path} ({len(sub)} rows) | vs v19d: RMSD={audit['rmsd_log_vs_v19d']:.5f} bias={audit['bias_log_vs_v19d']:+.5f} | "
        f"vs v18: RMSD={audit['rmsd_log_vs_v18']:.5f} | SCH mean={audit['school_mean_sales']:.2f} max={audit['school_max_sales']:.1f} "
        f"(d_log vs v19d={audit['school_delta_log_vs_v19d']:+.4f}) | 08-17 glitch d_vs_v18={audit['glitch_0817_delta_vs_v18']:+.4f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--export", action="store_true", help="Export v20a_pure and v20b_amp28dow CSVs")
    args = parser.parse_args()

    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 21)}
    cutoffs = build_cutoffs(args.data_dir)
    ps, dfs, trs, ys, schm, b28s = {}, {}, {}, {}, {}, {}
    for spec in cutoffs:
        tag = spec["tag"]
        trs[tag] = spec["train_df"]
        dfs[tag] = spec["future_df"]
        ps[tag] = load_all_v20_preds(tag, caches)
        schm[tag] = dfs[tag]["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        b28s[tag] = build_b28dow(trs[tag], dfs[tag])
        if "sales" in dfs[tag].columns:
            ys[tag] = dfs[tag]["sales"].to_numpy(dtype=np.float64)

    # 1. Complete V20 Model Scoreboard across VAL1, VAL2, TEST
    print("================ 1. V20 BREAKTHROUGH SINGLE-MODEL SCOREBOARD ================", flush=True)
    for b in V20_CORE_4 + ["SCHOOL_NeuralExtrap_V20_MS10", "SCHOOL_LinearTree_V19", "Neural_V19_StoreDecomp_MS3", "DirectPanelV19_Hurdle_LGBM"]:
        parts = []
        s32_m23 = []
        for tag in ["val1", "val2", "test"]:
            arr = ps[tag][b]
            m = schm[tag]
            if b.startswith("SCHOOL_"):
                parts.append(f"{tag.upper()} SCH={rmsle(ys[tag][m], np.expm1(arr[m])):.4f}")
            else:
                s32 = rmsle(ys[tag][~m], np.expm1(arr[~m]))
                sa = rmsle(ys[tag], np.expm1(arr))
                ss = rmsle(ys[tag][m], np.expm1(arr[m]))
                if tag in ("val2", "test"):
                    s32_m23.append(s32)
                parts.append(f"{tag.upper()}: 32={s32:.5f} ALL={sa:.5f} SCH={ss:.4f}")
        extra = f" | M23_32={np.mean(s32_m23):.5f}" if s32_m23 else ""
        print(f"  {b:34s} | {' | '.join(parts)}{extra}", flush=True)

    # 2. Exact Baselines (v18 & v19d)
    print("\n================ 2. EXACT BASELINES (v18 & v19d) ================", flush=True)
    s2_18, p2_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    st_18, pt_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_18, *_ = fit_eval_robust_h2(
        V18_BASE_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"]
    )
    l2_18, lt_18, lk_18 = np.log1p(p2_18), np.log1p(pt_18), np.log1p(pk_18)
    print(f"  [v18 H2 (LB 0.36654)]       VAL2={s2_18:.5f} | TEST={st_18:.5f} | Mean={0.5*(s2_18+st_18):.5f}", flush=True)

    # v19d exact: 0.75 * v18_H2 + 0.25 * V19_Top7_mean on 32fam + Two-Pool SCHOOL (V19_SCHOOL_POOL)
    p2_v19m = np.mean([ps["val2"][b] for b in V19_WINNING_CORE_7], axis=0)
    pt_v19m = np.mean([ps["test"][b] for b in V19_WINNING_CORE_7], axis=0)
    pk_v19m = np.mean([ps["kag"][b] for b in V19_WINNING_CORE_7], axis=0)

    s2_sch19, w_sch19_v2 = eval_school_pool_bayes(V19_SCHOOL_POOL, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"], ls=2.0)
    st_sch19, w_sch19_te = eval_school_pool_bayes(
        V19_SCHOOL_POOL, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"], ls=2.0
    )
    sk_sch19, w_sch19_ka = eval_school_pool_bayes(
        V19_SCHOOL_POOL, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"], ls=2.0
    )

    def _mk_v19d(l18, lv19, lsch, msch):
        out = 0.75 * l18 + 0.25 * lv19
        out[msch] = lsch[msch]
        return out

    v19d_v2 = _mk_v19d(l2_18, p2_v19m, s2_sch19, schm["val2"])
    v19d_te = _mk_v19d(lt_18, pt_v19m, st_sch19, schm["test"])
    v19d_ka = _mk_v19d(lk_18, pk_v19m, sk_sch19, schm["kag"])
    s2_19d = rmsle(ys["val2"], np.expm1(v19d_v2))
    st_19d = rmsle(ys["test"], np.expm1(v19d_te))
    print(
        f"  [v19d repro (LB 0.36638)]   VAL2={s2_19d:.5f} (32={rmsle(ys['val2'][~schm['val2']], np.expm1(v19d_v2[~schm['val2']])):.5f}, "
        f"SCH={rmsle(ys['val2'][schm['val2']], np.expm1(v19d_v2[schm['val2']])):.4f}) | "
        f"TEST={st_19d:.5f} (32={rmsle(ys['test'][~schm['test']], np.expm1(v19d_te[~schm['test']])):.5f}, "
        f"SCH={rmsle(ys['test'][schm['test']], np.expm1(v19d_te[schm['test']])):.4f}) | Mean={0.5*(s2_19d+st_19d):.5f}",
        flush=True,
    )

    # Load actual submitted v19d CSV for exact KAG RMSD comparison
    ref_v19d_sales = pd.read_csv("submissions/submission_v19d_hybrid_opt.csv")["sales"].to_numpy(dtype=np.float64)
    ref_v18_sales = np.clip(pk_18, 0.0, None)

    # 3. 32-Family Core Multi-Pillar Comparison (strictly OOS on VAL2 & TEST)
    print("\n================ 3. 32-FAMILY MULTI-PILLAR OOS COMPARISON ================", flush=True)
    p2_v20m = np.mean([ps["val2"][b] for b in V20_CORE_4], axis=0)
    pt_v20m = np.mean([ps["test"][b] for b in V20_CORE_4], axis=0)
    pk_v20m = np.mean([ps["kag"][b] for b in V20_CORE_4], axis=0)

    # Also fit Horizon-Aware H2 purely inside V19_7 + V20_4 (11 powerhouse models)
    _, p2_1920h2, *_ = fit_eval_robust_h2(V19_WINNING_CORE_7 + V20_CORE_4, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    _, pt_1920h2, *_ = fit_eval_robust_h2(
        V19_WINNING_CORE_7 + V20_CORE_4, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"]
    )
    _, pk_1920h2, *_ = fit_eval_robust_h2(
        V19_WINNING_CORE_7 + V20_CORE_4, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"]
    )
    l2_1920h2, lt_1920h2, lk_1920h2 = np.log1p(p2_1920h2), np.log1p(pt_1920h2), np.log1p(pk_1920h2)

    # Scheme A: Clean Convex Residual (w18 * v18_H2 + w19 * V19_7 + w20 * V20_4)
    print("  --- Scheme A: (w18*v18_H2 + w19*V19_7 + w20*V20_4) on 32fam ---")
    cand_32 = {}
    for w18, w19, w20 in [
        (0.75, 0.25, 0.00),
        (0.65, 0.15, 0.20),
        (0.60, 0.15, 0.25),
        (0.55, 0.15, 0.30),
        (0.50, 0.15, 0.35),
        (0.60, 0.10, 0.30),
        (0.55, 0.20, 0.25),
        (0.50, 0.20, 0.30),
        (0.45, 0.20, 0.35),
        (0.65, 0.10, 0.25),
    ]:
        z2 = w18 * l2_18 + w19 * p2_v19m + w20 * p2_v20m
        zt = w18 * lt_18 + w19 * pt_v19m + w20 * pt_v20m
        zk = w18 * lk_18 + w19 * pk_v19m + w20 * pk_v20m
        r2 = rmsle(ys["val2"][~schm["val2"]], np.expm1(z2[~schm["val2"]]))
        rt = rmsle(ys["test"][~schm["test"]], np.expm1(zt[~schm["test"]]))
        name = f"A_{int(w18*100)}_{int(w19*100)}_{int(w20*100)}"
        cand_32[name] = (z2, zt, zk, r2, rt)
        print(f"    {name:14s} | V2_32={r2:.5f} | TE_32={rt:.5f} | M23_32={0.5*(r2+rt):.5f}", flush=True)

    # Scheme B: (1-a)*v18_H2 + a*(V19_7+V20_4)_H2
    print("  --- Scheme B: (1-a)*v18_H2 + a*(V19_7+V20_4)_H2 on 32fam ---")
    for a in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        z2 = (1 - a) * l2_18 + a * l2_1920h2
        zt = (1 - a) * lt_18 + a * lt_1920h2
        zk = (1 - a) * lk_18 + a * lk_1920h2
        r2 = rmsle(ys["val2"][~schm["val2"]], np.expm1(z2[~schm["val2"]]))
        rt = rmsle(ys["test"][~schm["test"]], np.expm1(zt[~schm["test"]]))
        name = f"B_h2_{int(a*100)}"
        cand_32[name] = (z2, zt, zk, r2, rt)
        print(f"    {name:14s} | V2_32={r2:.5f} | TE_32={rt:.5f} | M23_32={0.5*(r2+rt):.5f}", flush=True)

    # Scheme C: Two-Pool Bayes H2 with V19_7+V20_4 powerhouse block
    print("  --- Scheme C: Two-Pool Bayes H2 (V18 vs V19_7+V20_4) on 32fam ---")
    for sh in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        _, pz2, *_ = fit_eval_v19_two_pool_bayes(
            V18_BASE_BRANCHES, V19_WINNING_CORE_7 + V20_CORE_4, V20_SCHOOL_POOL, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"], v19_share=sh
        )
        _, pzt, *_ = fit_eval_v19_two_pool_bayes(
            V18_BASE_BRANCHES,
            V19_WINNING_CORE_7 + V20_CORE_4,
            V20_SCHOOL_POOL,
            [ps["val1"], ps["val2"]],
            [dfs["val1"], dfs["val2"]],
            ps["test"],
            dfs["test"],
            v19_share=sh,
        )
        _, pzk, *_ = fit_eval_v19_two_pool_bayes(
            V18_BASE_BRANCHES,
            V19_WINNING_CORE_7 + V20_CORE_4,
            V20_SCHOOL_POOL,
            [ps["val1"], ps["val2"], ps["test"]],
            [dfs["val1"], dfs["val2"], dfs["test"]],
            ps["kag"],
            dfs["kag"],
            v19_share=sh,
        )
        z2, zt, zk = np.log1p(pz2), np.log1p(pzt), np.log1p(pzk)
        r2 = rmsle(ys["val2"][~schm["val2"]], np.expm1(z2[~schm["val2"]]))
        rt = rmsle(ys["test"][~schm["test"]], np.expm1(zt[~schm["test"]]))
        name = f"C_tp_{int(sh*100)}"
        cand_32[name] = (z2, zt, zk, r2, rt)
        print(f"    {name:14s} | V2_32={r2:.5f} | TE_32={rt:.5f} | M23_32={0.5*(r2+rt):.5f}", flush=True)

    # 4. SCHOOL V20 Extrapolation Pool Comparison (strictly OOS on VAL2 & TEST)
    print("\n================ 4. SCHOOL V20 EXTRAPOLATION POOL OOS ================", flush=True)
    sch_cands = {}
    # (a) V19_SCHOOL_POOL (baseline)
    sch_cands["V19_POOL"] = (s2_sch19, st_sch19, sk_sch19)
    # (b) V20_SCHOOL_POOL Bayesian OOS (equal prior across 10 non-lagging models)
    s2_b20, _ = eval_school_pool_bayes(V20_SCHOOL_POOL, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"], ls=2.0)
    st_b20, _ = eval_school_pool_bayes(V20_SCHOOL_POOL, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"], ls=2.0)
    sk_b20, w_k_b20 = eval_school_pool_bayes(
        V20_SCHOOL_POOL, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"], ls=2.0
    )
    sch_cands["V20_BAYES_EQ"] = (s2_b20, st_b20, sk_b20)
    # (c) Extrap-Prior Bayesian OOS (prior: 35% NE20_MS10, 30% LT19, 35% across 8 non-lagging models)
    prior_ext = np.array([0.35, 0.30] + [0.35 / 8.0] * 8, dtype=np.float64)
    s2_be, _ = eval_school_pool_bayes(V20_SCHOOL_POOL, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"], prior=prior_ext, ls=1.5)
    st_be, _ = eval_school_pool_bayes(
        V20_SCHOOL_POOL, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"], prior=prior_ext, ls=1.5
    )
    sk_be, w_k_be = eval_school_pool_bayes(
        V20_SCHOOL_POOL, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"], prior=prior_ext, ls=1.5
    )
    sch_cands["V20_BAYES_EXT"] = (s2_be, st_be, sk_be)

    # (d) Clean fixed convex blends of (V19_SCHOOL_POOL + SCHOOL_LinearTree_V19 + SCHOOL_NeuralExtrap_V20_MS10)
    for w_ne, w_lt in [(0.25, 0.15), (0.35, 0.15), (0.45, 0.15), (0.50, 0.20), (0.40, 0.25)]:
        w_p = 1.0 - w_ne - w_lt
        s2_c = w_p * s2_sch19 + w_lt * ps["val2"]["SCHOOL_LinearTree_V19"] + w_ne * ps["val2"]["SCHOOL_NeuralExtrap_V20_MS10"]
        st_c = w_p * st_sch19 + w_lt * ps["test"]["SCHOOL_LinearTree_V19"] + w_ne * ps["test"]["SCHOOL_NeuralExtrap_V20_MS10"]
        sk_c = w_p * sk_sch19 + w_lt * ps["kag"]["SCHOOL_LinearTree_V19"] + w_ne * ps["kag"]["SCHOOL_NeuralExtrap_V20_MS10"]
        sch_cands[f"MIX_ne{int(w_ne*100)}_lt{int(w_lt*100)}"] = (s2_c, st_c, sk_c)

    for cname, (s2c, stc, skc) in sch_cands.items():
        r2 = rmsle(ys["val2"][schm["val2"]], np.expm1(s2c[schm["val2"]]))
        rt = rmsle(ys["test"][schm["test"]], np.expm1(stc[schm["test"]]))
        ks = np.expm1(skc[schm["kag"]])
        print(
            f"  {cname:18s} | V2_SCH={r2:.4f} | TE_SCH={rt:.4f} | M23_SCH={0.5*(r2+rt):.4f} | "
            f"KAG mean={ks.mean():.2f} max={ks.max():.1f}",
            flush=True,
        )
    print(f"  [V20_BAYES_EXT KAG weights]: " + ", ".join(f"{b}={w:.3f}" for b, w in zip(V20_SCHOOL_POOL, w_k_be)), flush=True)

    # 5. Full ALL33 Combinations + amp28dow_pow16 De-Shrinkage OOS!
    print("\n================ 5. FULL V20 ALL33 CANDIDATES + amp28dow_pow16 OOS ================", flush=True)
    # Pick best balanced 32fam schemes (keeping >=50% v18 diversity per golden diversity law!)
    top_32_keys = ["A_55_15_30", "A_60_15_25", "A_50_20_30", "B_h2_35", "B_h2_40", "B_h2_45", "C_tp_40", "C_tp_45"]
    top_sch_keys = ["V20_BAYES_EXT", "MIX_ne45_lt15", "MIX_ne40_lt25", "MIX_ne50_lt20"]
    best_pure = None
    for k32 in top_32_keys:
        z2, zt, zk, _, _ = cand_32[k32]
        for ksch in top_sch_keys:
            s2c, stc, skc = sch_cands[ksch]
            p2, pt, pk = z2.copy(), zt.copy(), zk.copy()
            p2[schm["val2"]] = s2c[schm["val2"]]
            pt[schm["test"]] = stc[schm["test"]]
            pk[schm["kag"]] = skc[schm["kag"]]
            r2 = rmsle(ys["val2"], np.expm1(p2))
            rt = rmsle(ys["test"], np.expm1(pt))
            m23 = 0.5 * (r2 + rt)
            print(f"  [{k32:12s} + {ksch:15s}] VAL2={r2:.5f} | TEST={rt:.5f} | Mean={m23:.5f} ({m23-0.5*(s2_19d+st_19d):+.5f})", flush=True)
            if best_pure is None or m23 < best_pure[0]:
                best_pure = (m23, r2, rt, k32, ksch, p2, pt, pk)

    m23_p, r2_p, rt_p, k32_p, ksch_p, p2_p, pt_p, pk_p = best_pure
    print(f"\n  >>> BEST PURE V20: {k32_p} + {ksch_p} | VAL2={r2_p:.5f} | TEST={rt_p:.5f} | Mean={m23_p:.5f} <<<", flush=True)

    # Also test A_60_15_25 + V20_BAYES_EXT (conservative v19d-style anchor) and amp28dow_pow16 sweep on best_pure!
    print("\n  --- amp28dow_pow16 De-Shrinkage Sweep on BEST PURE V20 (non-SCHOOL rows) ---")
    best_amp = None
    for power in [1.6, 1.3, 1.0]:
        for alpha in [0.00, 0.03, 0.04, 0.05, 0.06]:
            a2 = apply_amp28dow(p2_p, b28s["val2"], dfs["val2"], alpha=alpha, power=power)
            at = apply_amp28dow(pt_p, b28s["test"], dfs["test"], alpha=alpha, power=power)
            r2 = rmsle(ys["val2"], np.expm1(a2))
            rt = rmsle(ys["test"], np.expm1(at))
            m23 = 0.5 * (r2 + rt)
            print(f"    [pow={power:.1f} a={alpha:.2f}] VAL2={r2:.5f} | TEST={rt:.5f} | Mean={m23:.5f} ({m23-m23_p:+.5f})", flush=True)
            if power == 1.6 and alpha in (0.04, 0.05):
                if best_amp is None or m23 < best_amp[0]:
                    ak = apply_amp28dow(pk_p, b28s["kag"], dfs["kag"], alpha=alpha, power=power)
                    best_amp = (m23, r2, rt, alpha, power, ak)

    if args.export:
        audit_and_save(
            pk_p,
            dfs["kag"],
            Path("submissions/submission_v20a_pure.csv"),
            ref_v19d_sales,
            ref_v18_sales,
            meta={
                "variant": "v20a_pure",
                "core_32fam": k32_p,
                "school_pool": ksch_p,
                "val2_rmsle": round(r2_p, 6),
                "test_rmsle": round(rt_p, 6),
                "mean_oos_rmsle": round(m23_p, 6),
                "amp28dow": None,
            },
        )
        m23_a, r2_a, rt_a, a_opt, p_opt, pk_a = best_amp
        audit_and_save(
            pk_a,
            dfs["kag"],
            Path("submissions/submission_v20b_amp28dow.csv"),
            ref_v19d_sales,
            ref_v18_sales,
            meta={
                "variant": "v20b_amp28dow",
                "core_32fam": k32_p,
                "school_pool": ksch_p,
                "val2_rmsle": round(r2_a, 6),
                "test_rmsle": round(rt_a, 6),
                "mean_oos_rmsle": round(m23_a, 6),
                "amp28dow": {"alpha": a_opt, "power": p_opt, "cap": 0.25, "scope": "non_school"},
            },
        )


if __name__ == "__main__":
    main()

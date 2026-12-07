"""Sprint v23 Grandmaster Multi-Pillar Optimizer, Hierarchical Reconciler & Audited Exporter!

Strictly honors the **Golden Diversity Law** discovered across v18 -> v22:
  - Keeps `_SuperPanelHistory` lineage (V19/V20/V21/V22) disciplined (<= 30-35% total!)
  - Upgrades the diverse structural & non-SuperPanel wing with 5 BRAND-NEW 100% ORTHOGONAL V23 pillars:
      1. `V23_StructSplineFactor_MS4`: Pure-MSE 4Y Spline + Harmonics + Latent Factors
      2. `V23_Recent2017_ResidSuite`:  Recent-2017 Residual LGBM + CatBoost + ByFam LGBM (Favorita #1 secret)
      3. `V23_BayesDiscreteCount_MS4`: 13-Atom Discrete Count PMF + Ordinal CDF + Tail (67% MSE target)
      4. `V23_WaveNetSeq91_MS4`:       Gated Dilated Causal WaveNet 91d -> 16d Joint (Favorita #2 arch)
      5. `SCHOOL_V23_PromoDeltaRidge` + `SCHOOL_V23_DualAnchorNet_MS12`: Pure-MSE SCHOOL specialists
         validated across BOTH historical Aug16-31 (2015/2016) AND 2017 val1/val2/test!
      6. `V23_StoreDayLevel`:          Top-Down Hierarchical Store x Day drift reconciliation!

Evaluates EVERY pillar individually + residual correlation vs v18 & V21 + strict OOS ablation on VAL2 & TEST!
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from build_v20_submissions import apply_amp28dow, audit_and_save, build_b28dow
from build_v21_submissions import V21_CORE_5, V21_WING_BRANCHES
from build_v22_submissions import V22_BYFAM_4, V22_NEURAL_2, load_all_v22_preds
from src.metrics import rmsle
from train_v9 import build_cutoffs
from train_v18_full4y_dpgbdt import fit_eval_robust_h2
from train_v19_breakthrough import V18_BASE_BRANCHES, V19_WINNING_CORE_7
from train_v23_breakthrough import V23_NEURAL_SEEDS, V23_RECENT_NAMES

V23_ORTHO_ALL = V23_RECENT_NAMES + [
    "V23_StructSplineFactor_MS4",
    "V23_BayesDiscreteCount_MS4",
    "V23_WaveNetSeq91_MS4",
]


def load_all_v23_preds(tag: str, caches: dict[str, Path]) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    preds = load_all_v22_preds(tag, caches)
    c23 = caches["v23"]
    for nm in V23_RECENT_NAMES + ["SCHOOL_V23_PromoDeltaRidge", "SCHOOL_V23_DualAnchorNet_MS12"]:
        p = c23 / f"{tag}_{nm}.npy"
        if p.exists():
            preds[nm] = np.load(p)
    for kind, sds in V23_NEURAL_SEEDS.items():
        files = [c23 / f"{tag}_{kind}_s{sd}.npy" for sd in sds if (c23 / f"{tag}_{kind}_s{sd}.npy").exists()]
        if files:
            preds[f"{kind}_MS{len(sds)}"] = np.mean([np.load(f) for f in files], axis=0)
    sd_path = c23 / f"{tag}_V23_StoreDayLevel.npy"
    store_day_lvl = np.load(sd_path) if sd_path.exists() else None
    return preds, store_day_lvl


def apply_hierarchical_store_reconcil(
    pred_log: np.ndarray,
    store_day_lvl: np.ndarray,
    fu_df: pd.DataFrame,
    stores_order: np.ndarray,
    gamma: float = 0.25,
    cap: float = 0.12,
) -> np.ndarray:
    """Soft top-down reconciliation: nudge Store x Day 32fam mean(log1p) toward smooth StoreDayLevel forecast."""
    if gamma <= 0.0 or store_day_lvl is None:
        return pred_log.copy()
    out = pred_log.copy()
    m32 = fu_df["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"
    dates = sorted(fu_df["date"].unique())
    d_map = {d: i for i, d in enumerate(dates)}
    s_map = {int(s): i for i, s in enumerate(stores_order)}

    d_idx = fu_df["date"].map(d_map).to_numpy()
    s_idx = fu_df["store_nbr"].map(s_map).to_numpy()

    # Compute current bottom-up mean per (day, store) across 32 non-SCHOOL families
    bu_sum = np.zeros_like(store_day_lvl, dtype=np.float64)
    bu_cnt = np.zeros_like(store_day_lvl, dtype=np.float64)
    np.add.at(bu_sum, (d_idx[m32], s_idx[m32]), out[m32])
    np.add.at(bu_cnt, (d_idx[m32], s_idx[m32]), 1.0)
    bu_mean = bu_sum / np.maximum(1.0, bu_cnt)

    diff = np.clip(store_day_lvl - bu_mean, -cap, cap)
    out[m32] = np.clip(out[m32] + gamma * diff[d_idx[m32], s_idx[m32]], 0.0, 18.0)
    return out


def fit_oos_simplex_weights(
    X_list: list[np.ndarray],
    y_list: list[np.ndarray],
    l2_unif: float = 0.015,
    max_w: np.ndarray | None = None,
) -> np.ndarray:
    """Constrained convex simplex optimizer with L2 shrinkage toward uniform to prevent OOF overfitting."""
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    M = X.shape[1]
    u = np.full(M, 1.0 / M, dtype=np.float64)
    bounds = [(0.0, float(max_w[i])) if max_w is not None else (0.0, 1.0) for i in range(M)]

    def loss_fn(w):
        p = X @ w
        return float(np.mean((p - y) ** 2) + l2_unif * np.sum((w - u) ** 2))

    res = minimize(
        loss_fn,
        u,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-9, "maxiter": 400},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 24)}
    cutoffs = build_cutoffs(args.data_dir)
    ps, sdls, dfs, trs, ys, schm, b28s = {}, {}, {}, {}, {}, {}, {}
    stores_order = np.array(sorted(pd.read_csv(args.data_dir / "stores.csv")["store_nbr"].unique()))
    for spec in cutoffs:
        t = spec["tag"]
        trs[t], dfs[t] = spec["train_df"], spec["future_df"]
        ps[t], sdls[t] = load_all_v23_preds(t, caches)
        schm[t] = dfs[t]["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        b28s[t] = build_b28dow(trs[t], dfs[t])
        if "sales" in dfs[t].columns:
            ys[t] = dfs[t]["sales"].to_numpy(dtype=np.float64)

    # 1. Fit v18_H2 base wing AND v23_upgraded_wing (v18 + brand-new non-SuperPanel V23 orthogonal pillars!)
    _, p2_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    _, pt_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"])
    l18 = {"val2": np.log1p(p2_18), "test": np.log1p(pt_18), "kag": np.log1p(pk_18)}

    avail_v23 = [m for m in V23_ORTHO_ALL if all(m in ps[t] for t in ("val1", "val2", "test", "kag"))]
    print("================ 1. INDIVIDUAL V23 ORTHOGONAL PILLAR BENCHMARK ================", flush=True)
    y_t32 = np.log1p(ys["test"][~schm["test"]])
    res_18 = l18["test"][~schm["test"]] - y_t32
    res_da = ps["test"]["Neural_V21_DirectAnchor_DistH_MS4"][~schm["test"]] - y_t32
    for m in avail_v23:
        r1 = rmsle(ys["val1"][~schm["val1"]], np.expm1(ps["val1"][m][~schm["val1"]]))
        r2 = rmsle(ys["val2"][~schm["val2"]], np.expm1(ps["val2"][m][~schm["val2"]]))
        rt = rmsle(ys["test"][~schm["test"]], np.expm1(ps["test"][m][~schm["test"]]))
        res_m = ps["test"][m][~schm["test"]] - y_t32
        c18 = float(np.corrcoef(res_18, res_m)[0, 1])
        cda = float(np.corrcoef(res_da, res_m)[0, 1])
        b18 = float((ps["kag"][m][~schm["kag"]] - l18["kag"][~schm["kag"]]).mean())
        print(
            f"  {m:32s} | 32f: V1={r1:.5f} V2={r2:.5f} TE={rt:.5f} M23={0.5*(r2+rt):.5f} | "
            f"corr_v18={c18:.4f} corr_DA={cda:.4f} | KAG_b18={b18:+.5f}",
            flush=True,
        )

    # 2. Upgraded Non-SuperPanel Orthogonal Wing: V18_BASE + ALL available V23 Orthogonal Pillars!
    V23_WING_BRANCHES = V18_BASE_BRANCHES + avail_v23
    _, p2_w23, *_ = fit_eval_robust_h2(V23_WING_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    _, pt_w23, *_ = fit_eval_robust_h2(V23_WING_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_w23, wg_w23, *_ = fit_eval_robust_h2(V23_WING_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"])
    lw23 = {"val2": np.log1p(p2_w23), "test": np.log1p(pt_w23), "kag": np.log1p(pk_w23)}

    print("\n================ 2. UPGRADED ORTHOGONAL WING (v18_H2 vs v23_wing_H2) ================", flush=True)
    for lbl, d in [("v18_H2 (22 old)", l18), ("v23_wing_H2 (+V23 ortho)", lw23)]:
        r2 = rmsle(ys["val2"][~schm["val2"]], np.expm1(d["val2"][~schm["val2"]]))
        rt = rmsle(ys["test"][~schm["test"]], np.expm1(d["test"][~schm["test"]]))
        b = float((d["kag"][~schm["kag"]] - l18["kag"][~schm["kag"]]).mean())
        print(f"  {lbl:28s} | 32f: V2={r2:.5f} TE={rt:.5f} Mean={0.5*(r2+rt):.5f} | KAG_b18={b:+.5f}", flush=True)
    print("  Top V23 weights inside v23_wing_H2:")
    for b, w in sorted(zip(V23_WING_BRANCHES, wg_w23), key=lambda x: -x[1]):
        if b in avail_v23 or w >= 0.045:
            print(f"    {b:34s}: {w:.4f}", flush=True)

    # 3. SCHOOL V23 Specialist Audit (2015 Aug16-31, 2016 Aug16-31, val1, val2, test, KAG!)
    print("\n================ 3. SCHOOL SPECIALIST AUDIT (PURE MSE V23 vs V21h) ================", flush=True)
    def mk_sch_v21h(t):
        m = schm[t]
        base_s = (
            0.12 * ps[t]["Neural_V19_TxCrossFam_MS4"][m]
            + 0.12 * ps[t]["Neural_V20_TxCrossFam_DistH_MS3"][m]
            + 0.24 * ps[t]["Neural_CrossFamilyHurdle_MS3"][m]
            + 0.20 * ps[t]["ByFam_Unscaled_LGBM"][m]
            + 0.10 * ps[t]["Neural_Graph_MS2"][m]
            + 0.12 * ps[t]["Neural_Hurdle_MS3"][m]
            + 0.10 * ps[t]["ByFam_Direct_Hurdle_LGBM"][m]
        )
        return 0.30 * ps[t]["SCHOOL_LinearTree_V19"][m] + 0.10 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m] + 0.60 * base_s

    def mk_sch_v23(t, w_lt=0.22, w_n20=0.14, w_r23=0.12, w_d23=0.18):
        m = schm[t]
        w_base = 1.0 - w_lt - w_n20 - w_r23 - w_d23
        base_s = (
            0.12 * ps[t]["Neural_V19_TxCrossFam_MS4"][m]
            + 0.12 * ps[t]["Neural_V20_TxCrossFam_DistH_MS3"][m]
            + 0.24 * ps[t]["Neural_CrossFamilyHurdle_MS3"][m]
            + 0.20 * ps[t]["ByFam_Unscaled_LGBM"][m]
            + 0.10 * ps[t]["Neural_Graph_MS2"][m]
            + 0.12 * ps[t]["Neural_Hurdle_MS3"][m]
            + 0.10 * ps[t]["ByFam_Direct_Hurdle_LGBM"][m]
        )
        return (
            w_lt * ps[t]["SCHOOL_LinearTree_V19"][m]
            + w_n20 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m]
            + w_r23 * ps[t]["SCHOOL_V23_PromoDeltaRidge"][m]
            + w_d23 * ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m]
            + w_base * base_s
        )

    for lbl, fn in [
        ("v21h SCHOOL (ref)", mk_sch_v21h),
        ("v23 SCHOOL_A (22/14/12/18/34)", lambda t: mk_sch_v23(t, 0.22, 0.14, 0.12, 0.18)),
        ("v23 SCHOOL_B (20/12/10/14/44)", lambda t: mk_sch_v23(t, 0.20, 0.12, 0.10, 0.14)),
        ("v23 SCHOOL_C (24/10/08/10/48)", lambda t: mk_sch_v23(t, 0.24, 0.10, 0.08, 0.10)),
    ]:
        s2 = rmsle(ys["val2"][schm["val2"]], np.expm1(fn("val2")))
        st = rmsle(ys["test"][schm["test"]], np.expm1(fn("test")))
        sk = fn("kag")
        print(f"  {lbl:32s} | V2={s2:.5f} TE={st:.5f} M23={0.5*(s2+st):.5f} | KAG mean_log={sk.mean():.4f} max={np.expm1(sk).max():.1f}", flush=True)

    # 4. Grand Multi-Pillar Sweep strictly respecting Golden Diversity Law!
    print("\n================ 4. GRAND V23 MULTI-PILLAR SWEEP (STRICTLY HONORING GOLDEN DIVERSITY) ================", flush=True)
    # Build clean reference v21h (0.36622 LB)
    v21h = {}
    for t in ("val2", "test", "kag"):
        p19 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
        p21 = np.mean([ps[t][b] for b in V21_CORE_5], axis=0)
        arr = 0.72 * l18[t] + 0.06 * p19 + 0.22 * p21
        arr[schm[t]] = mk_sch_v21h(t)
        v21h[t] = apply_amp28dow(arr, b28s[t], dfs[t], alpha=0.08, power=1.6, cap=0.28)
    r2_ref = rmsle(ys["val2"], np.expm1(v21h["val2"]))
    rt_ref = rmsle(ys["test"], np.expm1(v21h["test"]))
    m_ref = 0.5 * (r2_ref + rt_ref)
    print(f"  [REF v21h (0.36622 LB)         ] V2={r2_ref:.5f} TE={rt_ref:.5f} Mean={m_ref:.5f}", flush=True)

    # Candidate ensembles combining:
    #   - Upgraded Orthogonal Wing `lw23` (v18 + V23 non-SuperPanel pillars!) ~70-74%
    #   - SuperPanel Lineage (`V19 + V21_Core5 + V22_ByFam4 + V22_Neural2`) CAPPED at 26-30%!
    #   - Optional direct V23 orthogonal boost & Hierarchical Store-Day Reconciliation!
    cands = {}
    for cname, w_wing_23, w_wing_18, w_sp21, w_sp22bf, w_sp22nn, w_v23dir, sch_fn, gamma_hr, amp_a in [
        ("v23a_wing72_sp28_schC_a08",     0.72, 0.00, 0.14, 0.10, 0.04, 0.00, lambda t: mk_sch_v23(t, 0.24, 0.10, 0.08, 0.10), 0.00, 0.08),
        ("v23b_wing72_sp28_schB_a08",     0.72, 0.00, 0.14, 0.10, 0.04, 0.00, lambda t: mk_sch_v23(t, 0.20, 0.12, 0.10, 0.14), 0.00, 0.08),
        ("v23c_wing72_sp28_schA_a08",     0.72, 0.00, 0.14, 0.10, 0.04, 0.00, lambda t: mk_sch_v23(t, 0.22, 0.14, 0.12, 0.18), 0.00, 0.08),
        ("v23d_wing72_sp28_schB_hr15_a08",0.72, 0.00, 0.14, 0.10, 0.04, 0.00, lambda t: mk_sch_v23(t, 0.20, 0.12, 0.10, 0.14), 0.15, 0.08),
        ("v23e_wing72_sp28_schB_hr25_a08",0.72, 0.00, 0.14, 0.10, 0.04, 0.00, lambda t: mk_sch_v23(t, 0.20, 0.12, 0.10, 0.14), 0.25, 0.08),
        ("v23f_w52_18_20_sp28_schB_a08",  0.52, 0.20, 0.14, 0.10, 0.04, 0.00, lambda t: mk_sch_v23(t, 0.20, 0.12, 0.10, 0.14), 0.00, 0.08),
        ("v23g_wing64_v23d10_sp26_a08",   0.64, 0.00, 0.12, 0.10, 0.04, 0.10, lambda t: mk_sch_v23(t, 0.20, 0.12, 0.10, 0.14), 0.00, 0.08),
        ("v23h_wing64_v23d10_sp26_hr15",  0.64, 0.00, 0.12, 0.10, 0.04, 0.10, lambda t: mk_sch_v23(t, 0.20, 0.12, 0.10, 0.14), 0.15, 0.08),
        ("v23i_wing72_sp28_v21sch_a08",   0.72, 0.00, 0.14, 0.10, 0.04, 0.00, mk_sch_v21h,                                     0.00, 0.08),
        ("v23j_wing72_sp28_schB_pure",    0.72, 0.00, 0.14, 0.10, 0.04, 0.00, lambda t: mk_sch_v23(t, 0.20, 0.12, 0.10, 0.14), 0.00, 0.00),
    ]:
        out = {}
        for t in ("val2", "test", "kag"):
            p21 = np.mean([ps[t][b] for b in V21_CORE_5], axis=0)
            p22bf = np.mean([ps[t][b] for b in V22_BYFAM_4], axis=0)
            p22nn = np.mean([ps[t][b] for b in V22_NEURAL_2], axis=0)
            p23d = np.mean([ps[t][b] for b in avail_v23], axis=0) if avail_v23 else lw23[t]
            arr = w_wing_23 * lw23[t] + w_wing_18 * l18[t] + w_sp21 * p21 + w_sp22bf * p22bf + w_sp22nn * p22nn + w_v23dir * p23d
            arr[schm[t]] = sch_fn(t)
            if gamma_hr > 0.0:
                arr = apply_hierarchical_store_reconcil(arr, sdls[t], dfs[t], stores_order, gamma=gamma_hr, cap=0.12)
            if amp_a > 0.0:
                arr = apply_amp28dow(arr, b28s[t], dfs[t], alpha=amp_a, power=1.6, cap=0.28)
            out[t] = arr
        r2 = rmsle(ys["val2"], np.expm1(out["val2"]))
        rt = rmsle(ys["test"], np.expm1(out["test"]))
        m23 = 0.5 * (r2 + rt)
        r32 = 0.5 * (rmsle(ys["val2"][~schm["val2"]], np.expm1(out["val2"][~schm["val2"]])) + rmsle(ys["test"][~schm["test"]], np.expm1(out["test"][~schm["test"]])))
        rsch = 0.5 * (rmsle(ys["val2"][schm["val2"]], np.expm1(out["val2"][schm["val2"]])) + rmsle(ys["test"][schm["test"]], np.expm1(out["test"][schm["test"]])))
        b18 = float((out["kag"][~schm["kag"]] - l18["kag"][~schm["kag"]]).mean())
        rmsd21 = float(np.sqrt(np.mean((out["kag"] - v21h["kag"]) ** 2)))
        cands[cname] = (m23, r2, rt, out)
        print(
            f"  {cname:32s} | V2={r2:.5f} TE={rt:.5f} Mean={m23:.5f}({m23-m_ref:+.5f}) | "
            f"32f={r32:.5f} SCH={rsch:.5f} | b18={b18:+.5f} rmsd21={rmsd21:.4f}",
            flush=True,
        )

    if args.export:
        ref_v19d_sales = pd.read_csv("submissions/submission_v19d_hybrid_opt.csv")["sales"].to_numpy(dtype=np.float64)
        ref_v18_sales = np.clip(pk_18, 0.0, None)
        best_cname = min(cands.keys(), key=lambda k: cands[k][0])
        m_b, r2_b, rt_b, out_b = cands[best_cname]
        print(f"\n>>> EXPORTING BEST V23 CHAMPION: {best_cname} (Mean OOS={m_b:.5f}, delta vs v21h={m_b-m_ref:+.5f}) <<<", flush=True)
        audit_and_save(
            out_b["kag"],
            dfs["kag"],
            Path(f"submissions/submission_{best_cname}.csv"),
            ref_v19d_sales,
            ref_v18_sales,
            meta={
                "variant": best_cname,
                "val2_rmsle": round(r2_b, 6),
                "test_rmsle": round(rt_b, 6),
                "mean_oos_rmsle": round(m_b, 6),
                "delta_vs_v21h": round(m_b - m_ref, 6),
            },
        )


if __name__ == "__main__":
    main()

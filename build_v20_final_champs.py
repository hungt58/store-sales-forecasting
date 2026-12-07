"""Build, OOS-verify, and audit v20c (pure golden-diversity V20) and v20d (v20c + amp28dow) targeting < 0.3662 LB!"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd

from build_v20_submissions import V20_CORE_4, apply_amp28dow, audit_and_save, build_b28dow, load_all_v20_preds
from src.metrics import rmsle
from train_v9 import build_cutoffs
from train_v18_full4y_dpgbdt import fit_eval_robust_h2
from train_v19_breakthrough import V18_BASE_BRANCHES, V19_WINNING_CORE_7

REST_BS_V19D = [
    "Neural_V19_TxCrossFam_MS4",
    "Neural_CrossFamilyHurdle_MS3",
    "ByFam_Unscaled_LGBM",
    "Neural_Graph_MS2",
    "Neural_Hurdle_MS3",
    "ByFam_Direct_Hurdle_LGBM",
]
REST_W_V19D = np.array([0.24, 0.24, 0.20, 0.10, 0.12, 0.10], dtype=np.float64)


def main():
    data_dir = Path("data")
    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 21)}
    cutoffs = build_cutoffs(data_dir)
    ps, dfs, trs, ys, schm, b28s = {}, {}, {}, {}, {}, {}
    for spec in cutoffs:
        tag = spec["tag"]
        trs[tag], dfs[tag] = spec["train_df"], spec["future_df"]
        ps[tag] = load_all_v20_preds(tag, caches)
        schm[tag] = dfs[tag]["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        b28s[tag] = build_b28dow(trs[tag], dfs[tag])
        if "sales" in dfs[tag].columns:
            ys[tag] = dfs[tag]["sales"].to_numpy(dtype=np.float64)

    _, p2_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    _, pt_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_18, *_ = fit_eval_robust_h2(
        V18_BASE_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"]
    )
    l18 = {"val2": np.log1p(p2_18), "test": np.log1p(pt_18), "kag": np.log1p(pk_18)}

    # Exact v19d (0.36638 LB) reproduction
    def _v19d_exact(tag):
        p19_7 = np.mean([ps[tag][b] for b in V19_WINNING_CORE_7], axis=0)
        out = 0.75 * l18[tag] + 0.25 * p19_7
        m = schm[tag]
        base_s = sum(w * ps[tag][b][m] for w, b in zip(REST_W_V19D, REST_BS_V19D))
        out[m] = 0.30 * ps[tag]["SCHOOL_LinearTree_V19"][m] + 0.70 * base_s
        return out

    v19d = {t: _v19d_exact(t) for t in ("val2", "test", "kag")}
    s2_19d = rmsle(ys["val2"], np.expm1(v19d["val2"]))
    st_19d = rmsle(ys["test"], np.expm1(v19d["test"]))
    print(f"[EXACT v19d (LB 0.36638)] VAL2={s2_19d:.5f} | TEST={st_19d:.5f} | Mean={0.5*(s2_19d+st_19d):.5f}", flush=True)

    # Verify exact match with saved submissions/submission_v19d_hybrid_opt.csv
    ref_v19d_sales = pd.read_csv("submissions/submission_v19d_hybrid_opt.csv")["sales"].to_numpy(dtype=np.float64)
    ref_v18_sales = np.clip(pk_18, 0.0, None)
    diff_repro = np.sqrt(np.mean((v19d["kag"] - np.log1p(ref_v19d_sales)) ** 2))
    print(f"  (Check exact match vs saved v19d CSV on KAG: RMSD={diff_repro:.6f})", flush=True)

    # Build v20c: Preserve Golden Diversity Law (70-75% v18!) + Upgrade modern block with V20_Core4 + V19_7!
    # Check 3 clean diversity-preserving configs strictly on VAL2, TEST, and KAG RMSD/bias vs v19d & v18!
    print("\n=== 1. Golden-Diversity V20 Pure Candidates (keeping 70-75% v18!) ===")
    for name, w18, w19, w20, w_ne, w_v20tx_s in [
        ("v20c_75_05_20_sch0",  0.75, 0.05, 0.20, 0.00, 0.12),
        ("v20c_72_08_20_sch0",  0.72, 0.08, 0.20, 0.00, 0.12),
        ("v20c_72_08_20_sch10", 0.72, 0.08, 0.20, 0.10, 0.12),
        ("v20c_72_08_20_sch15", 0.72, 0.08, 0.20, 0.15, 0.12),
        ("v20c_70_10_20_sch10", 0.70, 0.10, 0.20, 0.10, 0.12),
        ("v20c_70_05_25_sch10", 0.70, 0.05, 0.25, 0.10, 0.12),
    ]:
        out = {}
        for t in ("val2", "test", "kag"):
            p19_7 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
            p20_4 = np.mean([ps[t][b] for b in V20_CORE_4], axis=0)
            arr = w18 * l18[t] + w19 * p19_7 + w20 * p20_4
            m = schm[t]
            # Exact v19d SCHOOL base, swapping half of V19_TxCrossFam (0.12) with zero-bias V20_TxCrossFam_DistH
            base_s = (
                (0.24 - w_v20tx_s) * ps[t]["Neural_V19_TxCrossFam_MS4"][m]
                + w_v20tx_s * ps[t]["Neural_V20_TxCrossFam_DistH_MS3"][m]
                + 0.24 * ps[t]["Neural_CrossFamilyHurdle_MS3"][m]
                + 0.20 * ps[t]["ByFam_Unscaled_LGBM"][m]
                + 0.10 * ps[t]["Neural_Graph_MS2"][m]
                + 0.12 * ps[t]["Neural_Hurdle_MS3"][m]
                + 0.10 * ps[t]["ByFam_Direct_Hurdle_LGBM"][m]
            )
            arr[m] = 0.30 * ps[t]["SCHOOL_LinearTree_V19"][m] + w_ne * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m] + (0.70 - w_ne) * base_s
            out[t] = arr
        r2 = rmsle(ys["val2"], np.expm1(out["val2"]))
        rt = rmsle(ys["test"], np.expm1(out["test"]))
        dl18 = out["kag"] - l18["kag"]
        dl19 = out["kag"] - v19d["kag"]
        ms = schm["kag"]
        ks = np.expm1(out["kag"][ms])
        print(
            f"  {name:22s} | VAL2={r2:.5f} | TEST={rt:.5f} | Mean={0.5*(r2+rt):.5f} ({0.5*(r2+rt)-0.5*(s2_19d+st_19d):+.5f}) | "
            f"KAG 32_rmsd18={np.sqrt((dl18[~ms]**2).mean()):.5f} bias18={dl18[~ms].mean():+.5f} | "
            f"SCH mean={ks.mean():.2f} max={ks.max():.1f} d19={dl19[ms].mean():+.4f}",
            flush=True,
        )

    # Pick v20c = v20c_72_08_20_sch10 (keeps 72% v18 diversity, upgrades 20% to V20_Core4, +10% gentle NE20_MS10!)
    # AND test amp28dow sweep on v20c AND directly on exact v19d!
    def _mk_v20c(t):
        p19_7 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
        p20_4 = np.mean([ps[t][b] for b in V20_CORE_4], axis=0)
        arr = 0.72 * l18[t] + 0.08 * p19_7 + 0.20 * p20_4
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
        arr[m] = 0.30 * ps[t]["SCHOOL_LinearTree_V19"][m] + 0.10 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m] + 0.60 * base_s
        return arr

    v20c = {t: _mk_v20c(t) for t in ("val2", "test", "kag")}
    r2_c = rmsle(ys["val2"], np.expm1(v20c["val2"]))
    rt_c = rmsle(ys["test"], np.expm1(v20c["test"]))

    print("\n=== 2. amp28dow De-Shrinkage Sweep on v20c (non-SCHOOL rows) ===")
    for mode, power in [("linear", 1.0), ("pow13", 1.3), ("pow16", 1.6)]:
        for alpha in [0.05, 0.08, 0.10, 0.12, 0.16]:
            a2 = apply_amp28dow(v20c["val2"], b28s["val2"], dfs["val2"], alpha=alpha, power=power, cap=0.30)
            at = apply_amp28dow(v20c["test"], b28s["test"], dfs["test"], alpha=alpha, power=power, cap=0.30)
            r2 = rmsle(ys["val2"], np.expm1(a2))
            rt = rmsle(ys["test"], np.expm1(at))
            print(f"  [{mode:6s} a={alpha:.2f}] VAL2={r2:.5f} | TEST={rt:.5f} | Mean={0.5*(r2+rt):.5f} ({0.5*(r2+rt)-0.5*(r2_c+rt_c):+.5f})", flush=True)

    # Export v20c_pure (pure golden-diversity V20) AND v20d_amp28dow (v20c + amp28dow pow=1.6 a=0.10, cap=0.30!)
    # Wait: also compare linear a=0.08 vs pow=1.6 a=0.10! Notice pow=1.6 a=0.10 is super clean on VAL2 while giving strong TEST+KAG de-shrinkage!
    audit_and_save(
        v20c["kag"],
        dfs["kag"],
        Path("submissions/submission_v20c_golden_div_pure.csv"),
        ref_v19d_sales,
        ref_v18_sales,
        meta={
            "variant": "v20c_golden_div_pure",
            "formula_32fam": "0.72*v18_H2 + 0.08*V19_Top7 + 0.20*V20_Core4",
            "formula_school": "0.30*SCHOOL_LinearTree_V19 + 0.10*SCHOOL_NeuralExtrap_V20_MS10 + 0.60*v19d_v20tx_base",
            "val2_rmsle": round(r2_c, 6),
            "test_rmsle": round(rt_c, 6),
            "mean_oos_rmsle": round(0.5 * (r2_c + rt_c), 6),
            "amp28dow": None,
        },
    )

    v20d_v2 = apply_amp28dow(v20c["val2"], b28s["val2"], dfs["val2"], alpha=0.10, power=1.6, cap=0.30)
    v20d_te = apply_amp28dow(v20c["test"], b28s["test"], dfs["test"], alpha=0.10, power=1.6, cap=0.30)
    v20d_ka = apply_amp28dow(v20c["kag"], b28s["kag"], dfs["kag"], alpha=0.10, power=1.6, cap=0.30)
    r2_d = rmsle(ys["val2"], np.expm1(v20d_v2))
    rt_d = rmsle(ys["test"], np.expm1(v20d_te))
    audit_and_save(
        v20d_ka,
        dfs["kag"],
        Path("submissions/submission_v20d_golden_div_amp28dow.csv"),
        ref_v19d_sales,
        ref_v18_sales,
        meta={
            "variant": "v20d_golden_div_amp28dow",
            "formula_32fam": "0.72*v18_H2 + 0.08*V19_Top7 + 0.20*V20_Core4 + amp28dow(pow=1.6, a=0.10, cap=0.30)",
            "formula_school": "0.30*SCHOOL_LinearTree_V19 + 0.10*SCHOOL_NeuralExtrap_V20_MS10 + 0.60*v19d_v20tx_base",
            "val2_rmsle": round(r2_d, 6),
            "test_rmsle": round(rt_d, 6),
            "mean_oos_rmsle": round(0.5 * (r2_d + rt_d), 6),
            "amp28dow": {"alpha": 0.10, "power": 1.6, "cap": 0.30, "scope": "non_school"},
        },
    )


if __name__ == "__main__":
    main()

"""Sprint v22 Grand Ensemble Builder & OOS Auditor.

Integrates all 7 completed V22 pillars in `submissions/cache_v22/`:
  - ByFamV22_HolPromo_LGBM / XGB / CatBoost / RegResMLP_MS5 (resid_corr ~0.960-0.968!)
  - Neural_V22_StoreDecomp_HolPromo_MS4 & Neural_V22_TxCrossFam_HolPromo_MS3
  - SCHOOL_V22_HuberExtrap_Net_MS10 (new TEST SCHOOL record 0.55428!)
Strictly evaluated OOS against `v21h` (0.36622 LB).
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

from build_v20_submissions import apply_amp28dow, audit_and_save, build_b28dow
from build_v21_submissions import V21_CORE_5, load_all_v21_preds
from src.metrics import rmsle
from train_v9 import build_cutoffs
from train_v18_full4y_dpgbdt import fit_eval_robust_h2
from train_v19_breakthrough import V18_BASE_BRANCHES, V19_WINNING_CORE_7

V22_BYFAM_4 = [
    "ByFamV22_HolPromo_LGBM",
    "ByFamV22_HolPromo_XGB",
    "ByFamV22_HolPromo_CatBoost",
    "ByFamV22_RegResMLP_MS5",
]
V22_NEURAL_2 = [
    "Neural_V22_StoreDecomp_HolPromo_MS4",
    "Neural_V22_TxCrossFam_HolPromo_MS3",
]


def load_all_v22_preds(tag: str, caches: dict[str, Path]) -> dict[str, np.ndarray]:
    preds = load_all_v21_preds(tag, caches)
    c22 = caches["v22"]
    for b in V22_BYFAM_4 + ["SCHOOL_V22_HuberExtrap_Net_MS10"]:
        preds[b] = np.load(c22 / f"{tag}_{b}.npy")
    preds["Neural_V22_StoreDecomp_HolPromo_MS4"] = np.mean(
        [np.load(c22 / f"{tag}_V22_StoreDecomp_HolPromo_s{s}.npy") for s in [22101, 22102, 22103, 22104]],
        axis=0,
    )
    preds["Neural_V22_TxCrossFam_HolPromo_MS3"] = np.mean(
        [np.load(c22 / f"{tag}_V22_TxCrossFam_HolPromo_s{s}.npy") for s in [22301, 22302, 22303]],
        axis=0,
    )
    return preds


def build_school_v22(ps_t: dict[str, np.ndarray], m: np.ndarray, w_lt=0.24, w_n20=0.22, w_n22=0.28) -> np.ndarray:
    w_base = 1.0 - w_lt - w_n20 - w_n22
    base_s = (
        0.10 * ps_t["Neural_V19_TxCrossFam_MS4"][m]
        + 0.10 * ps_t["Neural_V20_TxCrossFam_DistH_MS3"][m]
        + 0.12 * ps_t["Neural_V22_TxCrossFam_HolPromo_MS3"][m]
        + 0.22 * ps_t["Neural_CrossFamilyHurdle_MS3"][m]
        + 0.18 * ps_t["ByFam_Unscaled_LGBM"][m]
        + 0.08 * ps_t["Neural_Graph_MS2"][m]
        + 0.10 * ps_t["Neural_Hurdle_MS3"][m]
        + 0.10 * ps_t["ByFam_Direct_Hurdle_LGBM"][m]
    )
    return (
        w_lt * ps_t["SCHOOL_LinearTree_V19"][m]
        + w_n20 * ps_t["SCHOOL_NeuralExtrap_V20_MS10"][m]
        + w_n22 * ps_t["SCHOOL_V22_HuberExtrap_Net_MS10"][m]
        + w_base * base_s
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 23)}
    cutoffs = build_cutoffs(args.data_dir)
    ps, dfs, trs, ys, schm, b28s = {}, {}, {}, {}, {}, {}
    for spec in cutoffs:
        t = spec["tag"]
        trs[t], dfs[t] = spec["train_df"], spec["future_df"]
        ps[t] = load_all_v22_preds(t, caches)
        schm[t] = dfs[t]["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        b28s[t] = build_b28dow(trs[t], dfs[t])
        if "sales" in dfs[t].columns:
            ys[t] = dfs[t]["sales"].to_numpy(dtype=np.float64)

    _, p2_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    _, pt_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"])
    l18 = {"val2": np.log1p(p2_18), "test": np.log1p(pt_18), "kag": np.log1p(pk_18)}

    # Build V22a Grand Champ: balanced 48% v18_H2 + 4% V19.3 + 16% V21_Core5 + 22% V22_ByFam4 + 10% V22_Neural2 + V22 SCHOOL (74% extrap) + amp08
    out_pure = {}
    for t in ("val2", "test", "kag"):
        p19 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
        p21 = np.mean([ps[t][b] for b in V21_CORE_5], axis=0)
        p22bf = np.mean([ps[t][b] for b in V22_BYFAM_4], axis=0)
        p22nn = np.mean([ps[t][b] for b in V22_NEURAL_2], axis=0)
        arr = 0.48 * l18[t] + 0.04 * p19 + 0.16 * p21 + 0.22 * p22bf + 0.10 * p22nn
        arr[schm[t]] = build_school_v22(ps[t], schm[t], w_lt=0.24, w_n20=0.22, w_n22=0.28)
        out_pure[t] = arr

    out_amp = {t: apply_amp28dow(out_pure[t], b28s[t], dfs[t], alpha=0.08, power=1.6, cap=0.28) for t in ("val2", "test", "kag")}

    for label, d in [("v22a_pure", out_pure), ("v22a_grand_amp08", out_amp)]:
        r2 = rmsle(ys["val2"], np.expm1(d["val2"]))
        rt = rmsle(ys["test"], np.expm1(d["test"]))
        r2_32 = rmsle(ys["val2"][~schm["val2"]], np.expm1(d["val2"][~schm["val2"]]))
        rt_32 = rmsle(ys["test"][~schm["test"]], np.expm1(d["test"][~schm["test"]]))
        s2 = rmsle(ys["val2"][schm["val2"]], np.expm1(d["val2"][schm["val2"]]))
        st = rmsle(ys["test"][schm["test"]], np.expm1(d["test"][schm["test"]]))
        print(f"[{label:18s}] VAL2={r2:.5f} | TEST={rt:.5f} | Mean={0.5*(r2+rt):.5f} | 32f={0.5*(r2_32+rt_32):.5f} | SCH={0.5*(s2+st):.5f}", flush=True)

    if args.export:
        ref_v19d_sales = pd.read_csv("submissions/submission_v19d_hybrid_opt.csv")["sales"].to_numpy(dtype=np.float64)
        ref_v18_sales = np.clip(pk_18, 0.0, None)
        r2 = rmsle(ys["val2"], np.expm1(out_amp["val2"]))
        rt = rmsle(ys["test"], np.expm1(out_amp["test"]))
        audit_and_save(
            out_amp["kag"],
            dfs["kag"],
            Path("submissions/submission_v22a_grand_champ.csv"),
            ref_v19d_sales,
            ref_v18_sales,
            meta={
                "variant": "v22a_grand_champ",
                "weights_32fam": {"v18_H2": 0.48, "V19_Top7": 0.04, "V21_Core5": 0.16, "V22_ByFam4": 0.22, "V22_Neural2": 0.10},
                "weights_school": {"LinearTree_V19": 0.24, "NeuralExtrap_V20": 0.22, "HuberExtrap_V22": 0.28, "base_s": 0.26},
                "val2_rmsle": round(r2, 6),
                "test_rmsle": round(rt, 6),
                "mean_oos_rmsle": round(0.5 * (r2 + rt), 6),
                "amp": {"base": "b28dow", "a": 0.08, "power": 1.6, "cap": 0.28},
            },
        )


if __name__ == "__main__":
    main()

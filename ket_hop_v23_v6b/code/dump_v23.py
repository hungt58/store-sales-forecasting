"""Sprint v23 Zero-Leakage Sparse-Routed Grandmaster Ensemble Exporter.

Combines ALL orthogonal model paradigms strictly honoring the Golden Diversity Law:
  - `v21h` core (72% v18_H2 + 6% V19.3 Top7 + 22% V21_Core5)
  - `V23_BayesDiscreteCount_MS4` (13-atom Discrete Count PMF + Ordinal CDF + Tail) routed smoothly by
    zero-leakage `train_df` low-count rate `lr = P(sales <= 15)`!
  - `V23_WaveNetSeq91_MS4` (Favorita 2nd-Place Gated Dilated Causal WaveNet 91d -> 16d Joint)
  - `V22_ByFam4` (`ByFamV22_HolPromo LGBM/XGB/CatBoost/RegResMLP_MS5`)
  - `V22_Neural2` (`StoreDecomp_HolPromo_MS4`, `TxCrossFam_HolPromo_MS3`)
  - `V23_Recent2017_Resid_CatBoost` (optional Favorita 1st-Place Recent-2017 Residual)
  - Upgraded `SCHOOL` blend integrating `SCHOOL_V23_DualAnchorNet_MS12` (Pure MSE) + `V20/V22/V19`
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
from build_v21_submissions import V21_CORE_5
from build_v22_submissions import V22_BYFAM_4, V22_NEURAL_2
from build_v23_submissions import load_all_v23_preds
from src.metrics import rmsle
from train_v9 import build_cutoffs
from train_v18_full4y_dpgbdt import fit_eval_robust_h2
from train_v19_breakthrough import V18_BASE_BRANCHES, V19_WINNING_CORE_7


def build_and_export_v23(
    variant: str,
    w_bdc_hi: float,
    w_wn_hi: float,
    w_v22bf: float,
    w_v22nn: float,
    w_rcb_hi: float,
    sch_mode: str,
    amp_a: float = 0.08,
    amp_pow: float = 1.6,
    amp_cap: float = 0.28,
    data_dir: Path = Path("data"),
) -> Path:
    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 24)}
    cutoffs = build_cutoffs(data_dir)
    ps, dfs, trs, ys, schm, b28s, low_rate = {}, {}, {}, {}, {}, {}, {}
    for spec in cutoffs:
        t = spec["tag"]
        trs[t], dfs[t] = spec["train_df"], spec["future_df"]
        ps[t], _ = load_all_v23_preds(t, caches)
        schm[t] = dfs[t]["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        b28s[t] = build_b28dow(trs[t], dfs[t])
        if "sales" in dfs[t].columns:
            ys[t] = dfs[t]["sales"].to_numpy(dtype=np.float64)
        sub = trs[t][trs[t]["date"] >= "2017-01-01"]
        fr = sub.groupby("family")["sales"].apply(lambda s: float((s <= 15.0).mean()))
        low_rate[t] = dfs[t]["family"].map(fr).to_numpy(dtype=np.float64)

    _, p2_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    _, pt_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"])
    l18 = {"val2": np.log1p(p2_18), "test": np.log1p(pt_18), "kag": np.log1p(pk_18)}

    def mk_sch_base(t: str) -> np.ndarray:
        m = schm[t]
        return (
            0.12 * ps[t]["Neural_V19_TxCrossFam_MS4"][m]
            + 0.12 * ps[t]["Neural_V20_TxCrossFam_DistH_MS3"][m]
            + 0.24 * ps[t]["Neural_CrossFamilyHurdle_MS3"][m]
            + 0.20 * ps[t]["ByFam_Unscaled_LGBM"][m]
            + 0.10 * ps[t]["Neural_Graph_MS2"][m]
            + 0.12 * ps[t]["Neural_Hurdle_MS3"][m]
            + 0.10 * ps[t]["ByFam_Direct_Hurdle_LGBM"][m]
        )

    def mk_sch(t: str) -> np.ndarray:
        m = schm[t]
        if sch_mode == "v21h":
            return 0.30 * ps[t]["SCHOOL_LinearTree_V19"][m] + 0.10 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m] + 0.60 * mk_sch_base(t)
        elif sch_mode == "pure3":
            return (
                0.24 * ps[t]["SCHOOL_LinearTree_V19"][m]
                + 0.20 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m]
                + 0.14 * ps[t]["SCHOOL_V22_HuberExtrap_Net_MS10"][m]
                + 0.08 * ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m]
                + 0.34 * mk_sch_base(t)
            )
        elif sch_mode == "nohub":
            return (
                0.26 * ps[t]["SCHOOL_LinearTree_V19"][m]
                + 0.24 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m]
                + 0.12 * ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m]
                + 0.38 * mk_sch_base(t)
            )
        elif sch_mode == "nohub_hi4":
            return (
                0.16 * ps[t]["SCHOOL_LinearTree_V19"][m]
                + 0.42 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m]
                + 0.16 * ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m]
                + 0.26 * mk_sch_base(t)
            )
        elif sch_mode == "nohub_hi3":
            return (
                0.18 * ps[t]["SCHOOL_LinearTree_V19"][m]
                + 0.38 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m]
                + 0.18 * ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m]
                + 0.26 * mk_sch_base(t)
            )
        elif sch_mode == "bal_sch3":
            return (
                0.27 * ps[t]["SCHOOL_LinearTree_V19"][m]
                + 0.19 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m]
                + 0.06 * ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m]
                + 0.06 * ps[t]["SCHOOL_V22_HuberExtrap_Net_MS10"][m]
                + 0.42 * mk_sch_base(t)
            )
        elif sch_mode == "gentle":
            return (
                0.28 * ps[t]["SCHOOL_LinearTree_V19"][m]
                + 0.16 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m]
                + 0.08 * ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m]
                + 0.48 * mk_sch_base(t)
            )
        raise ValueError(sch_mode)

    out = {}
    for t in ("val2", "test", "kag"):
        p19 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
        p21 = np.mean([ps[t][b] for b in V21_CORE_5], axis=0)
        v21h_32 = 0.72 * l18[t] + 0.06 * p19 + 0.22 * p21

        lr = low_rate[t]
        w_bdc = w_bdc_hi * lr
        w_wn = w_wn_hi * np.clip(lr, 0.15, 1.0)
        w_rcb = w_rcb_hi * lr
        w_base = 1.0 - w_bdc - w_wn - w_rcb - w_v22bf - w_v22nn

        p22b = np.mean([ps[t][b] for b in V22_BYFAM_4], axis=0)
        p22n = np.mean([ps[t][b] for b in V22_NEURAL_2], axis=0)

        arr = (
            w_base * v21h_32
            + w_bdc * ps[t]["V23_BayesDiscreteCount_MS4"]
            + w_wn * ps[t]["V23_WaveNetSeq91_MS4"]
            + w_rcb * ps[t]["V23_Recent2017_Resid_CatBoost"]
            + w_v22bf * p22b
            + w_v22nn * p22n
        )
        arr[schm[t]] = mk_sch(t)
        if amp_a > 0:
            arr = apply_amp28dow(arr, b28s[t], dfs[t], alpha=amp_a, power=amp_pow, cap=amp_cap)
        out[t] = arr
        os.makedirs("dump", exist_ok=True)
        np.save(f"dump/{variant}_{t}.npy", arr); np.save(f"dump/l18_{t}.npy", l18[t])
        dfs[t][["date", "store_nbr", "family"]].to_csv(f"dump/keys_{t}.csv", index=False)
        if t in ys: np.save(f"dump/y_{t}.npy", ys[t])

    r2 = rmsle(ys["val2"], np.expm1(out["val2"]))
    rt = rmsle(ys["test"], np.expm1(out["test"]))
    r2_32 = rmsle(ys["val2"][~schm["val2"]], np.expm1(out["val2"][~schm["val2"]]))
    rt_32 = rmsle(ys["test"][~schm["test"]], np.expm1(out["test"][~schm["test"]]))
    s2 = rmsle(ys["val2"][schm["val2"]], np.expm1(out["val2"][schm["val2"]]))
    st = rmsle(ys["test"][schm["test"]], np.expm1(out["test"][schm["test"]]))
    m23 = 0.5 * (r2 + rt)
    print(
        f"[{variant}] VAL2={r2:.5f} (32f={r2_32:.5f}, SCH={s2:.5f}) | "
        f"TEST={rt:.5f} (32f={rt_32:.5f}, SCH={st:.5f}) | Mean={m23:.5f}",
        flush=True,
    )

    ref_v19d_sales = pd.read_csv("submissions/submission_v19d_hybrid_opt.csv")["sales"].to_numpy(dtype=np.float64)
    ref_v18_sales = np.clip(pk_18, 0.0, None)
    out_path = Path(f"submissions/submission_{variant}.csv")
    audit_and_save(
        out["kag"],
        dfs["kag"],
        out_path,
        ref_v19d_sales,
        ref_v18_sales,
        meta={
            "variant": variant,
            "w_bdc_hi": w_bdc_hi,
            "w_wn_hi": w_wn_hi,
            "w_v22bf": w_v22bf,
            "w_v22nn": w_v22nn,
            "w_rcb_hi": w_rcb_hi,
            "sch_mode": sch_mode,
            "amp": {"base": "b28dow", "a": amp_a, "power": amp_pow, "cap": amp_cap},
            "val2_rmsle": round(r2, 6),
            "test_rmsle": round(rt, 6),
            "mean_oos_rmsle": round(m23, 6),
            "val2_32f": round(r2_32, 6),
            "test_32f": round(rt_32, 6),
            "school_mean_oos": round(0.5 * (s2 + st), 6),
        },
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--bdc", type=float, default=0.14)
    parser.add_argument("--wn", type=float, default=0.04)
    parser.add_argument("--v22bf", type=float, default=0.10)
    parser.add_argument("--v22nn", type=float, default=0.00)
    parser.add_argument("--rcb", type=float, default=0.00)
    parser.add_argument("--sch", type=str, default="pure3")
    parser.add_argument("--amp", type=float, default=0.08)
    args = parser.parse_args()
    build_and_export_v23(
        variant=args.variant,
        w_bdc_hi=args.bdc,
        w_wn_hi=args.wn,
        w_v22bf=args.v22bf,
        w_v22nn=args.v22nn,
        w_rcb_hi=args.rcb,
        sch_mode=args.sch,
        amp_a=args.amp,
    )


if __name__ == "__main__":
    main()

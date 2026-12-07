"""Sprint V25 Local Blender — Integrates Kaggle GPU Foundation Models (`Chronos-2` + `TabPFN v2`)
into our `v24e / v23m` (`0.36596` LB) Champion!

Usage (after downloading & unzipping `cache_v25_bundle.zip` into `submissions/cache_v25/`):
    python blend_v25_foundation.py --export

Aligns every `.npz` file strictly by exact row `id` (zero risk of row-order mismatch!), applies `p_open`,
audits individual OOS RMSLE + residual correlation against `v24e`, sweeps clean OOS foundation blend weights
strictly across `VAL1 / VAL2 / TEST`, and exports `submissions/submission_v25_foundation_champ.csv`.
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
from build_v21_submissions import V21_CORE_5
from build_v22_submissions import V22_BYFAM_4
from build_v23_submissions import load_all_v23_preds
from run_v24_meta_lab import apply_v23m_cal, load_all_70_models
from src.metrics import rmsle
from train_v9 import build_cutoffs
from train_v18_full4y_dpgbdt import fit_eval_robust_h2
from train_v19_breakthrough import V18_BASE_BRANCHES, V19_WINNING_CORE_7

V25_PILLARS = [
    "V25_Chronos2_Cov_Full",
    "V25_Chronos2_Cov_Recent2017",
    "V25_Chronos2_StoreCross_Full",
    "V25_TabPFN2_ByFam_Resid",
    "V25_TabPFN2_SCHOOL_4Y",
]


def load_v25_aligned(cache_dir: Path, tag: str, fu_df: pd.DataFrame, p_open: np.ndarray) -> dict[str, np.ndarray]:
    """Load `.npz` predictions from Kaggle GPU and align strictly by exact `id` to `fu_df`."""
    target_ids = fu_df["id"].to_numpy(dtype=np.int64)
    out = {}
    for name in V25_PILLARS:
        fp = cache_dir / f"{tag}_{name}.npz"
        if not fp.exists():
            continue
        z = np.load(fp)
        src_ids = z["id"].astype(np.int64)
        src_pred = z["pred"].astype(np.float64)
        if np.array_equal(src_ids, target_ids):
            aligned = src_pred
        else:
            id_to_val = dict(zip(src_ids.tolist(), src_pred.tolist()))
            aligned = np.array([id_to_val[int(i)] for i in target_ids], dtype=np.float64)
        out[name] = np.clip(aligned, 0.0, 14.0) * p_open
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--v25-dir", type=Path, default=Path("submissions/cache_v25"))
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    if not args.v25_dir.exists() or not list(args.v25_dir.glob("*.npz")):
        print(f"[INFO] No `.npz` files found in {args.v25_dir}.")
        print("  1. Run `notebooks/v25_kaggle_gpu_foundation_models.ipynb` on Kaggle GPU (T4/P100, Internet ON).")
        print("  2. Download `cache_v25_bundle.zip` and unzip its `.npz` files into `submissions/cache_v25/`.")
        print("  3. Re-run: `python blend_v25_foundation.py --export`")
        return

    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 24)}
    cutoffs = build_cutoffs(args.data_dir)
    all70, _ = load_all_70_models()

    ps, f25, dfs, trs, ys, schm, b28s, low_rate = {}, {}, {}, {}, {}, {}, {}, {}
    for spec in cutoffs:
        t = spec["tag"]
        trs[t], dfs[t] = spec["train_df"], spec["future_df"]
        ps[t], _ = load_all_v23_preds(t, caches)
        p_open = np.clip(np.load(caches["v9"] / f"{t}_p_open.npy"), 0.0, 1.0)
        f25[t] = load_v25_aligned(args.v25_dir, t, dfs[t], p_open)
        schm[t] = dfs[t]["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        b28s[t] = build_b28dow(trs[t], dfs[t])
        if "sales" in dfs[t].columns:
            ys[t] = dfs[t]["sales"].to_numpy(dtype=np.float64)
        sub = trs[t][trs[t]["date"] >= "2017-01-01"]
        fr = sub.groupby("family")["sales"].apply(lambda s: float((s <= 15.0).mean()))
        low_rate[t] = dfs[t]["family"].map(fr).to_numpy(dtype=np.float64)

    avail = [m for m in V25_PILLARS if all(m in f25[t] for t in ("val1", "val2", "test", "kag"))]
    print(f"Loaded complete 4-cutoff V25 Foundation Pillars: {avail}", flush=True)
    if not avail:
        raise RuntimeError("No complete 4-cutoff V25 `.npz` pillars found!")

    # Build exact v24e champion base (v23m + 10% repaired HFV2_Full4Y wing)
    _, p2_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    _, pt_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"])
    l18 = {"val1": np.mean([ps["val1"][b] for b in V18_BASE_BRANCHES], axis=0), "val2": np.log1p(p2_18), "test": np.log1p(pt_18), "kag": np.log1p(pk_18)}

    base_raw, base_cal = {}, {}
    for t in ("val1", "val2", "test", "kag"):
        p19 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
        p21 = np.mean([ps[t][b] for b in V21_CORE_5], axis=0)
        hf21 = 0.5 * all70[t]["v21_V21_HFV2_Full4Y"] + 0.5 * all70[t]["v21_V21_HFV2_Full4Y_Huber"]
        wing = 0.90 * l18[t] + 0.10 * hf21
        v21h_32 = 0.72 * wing + 0.06 * p19 + 0.22 * p21
        lr = low_rate[t]
        vb, vw, v22 = 0.12 * lr, 0.03 * np.clip(lr, 0.15, 1.0), 0.06
        wb = 1.0 - vb - vw - v22
        p22b = np.mean([ps[t][b] for b in V22_BYFAM_4], axis=0)
        arr = wb * v21h_32 + vb * ps[t]["V23_BayesDiscreteCount_MS4"] + vw * ps[t]["V23_WaveNetSeq91_MS4"] + v22 * p22b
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
        arr[m] = 0.26 * ps[t]["SCHOOL_LinearTree_V19"][m] + 0.24 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m] + 0.12 * ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m] + 0.38 * base_s
        base_raw[t] = arr
        base_cal[t] = apply_v23m_cal(apply_amp28dow(arr, b28s[t], dfs[t], alpha=0.08, power=1.6, cap=0.28), dfs[t])

    r1_0, r2_0, rt_0 = [rmsle(ys[t], np.expm1(base_cal[t])) for t in ("val1", "val2", "test")]
    m0 = 0.5 * (r2_0 + rt_0)
    print(f"\n[REF v24e Champion] V1={r1_0:.5f} | V2={r2_0:.5f} | TE={rt_0:.5f} | Mean={m0:.5f}", flush=True)

    # 1. Individual Foundation Pillar Audit + Residual Correlation vs v24e!
    print("\n================ 1. INDIVIDUAL V25 FOUNDATION PILLAR AUDIT ================", flush=True)
    y_t32 = np.log1p(ys["test"][~schm["test"]])
    res_base = base_cal["test"][~schm["test"]] - y_t32
    for m in avail:
        r1 = rmsle(ys["val1"][~schm["val1"]], np.expm1(f25["val1"][m][~schm["val1"]]))
        r2 = rmsle(ys["val2"][~schm["val2"]], np.expm1(f25["val2"][m][~schm["val2"]]))
        rt = rmsle(ys["test"][~schm["test"]], np.expm1(f25["test"][m][~schm["test"]]))
        s2 = rmsle(ys["val2"][schm["val2"]], np.expm1(f25["val2"][m][schm["val2"]]))
        st = rmsle(ys["test"][schm["test"]], np.expm1(f25["test"][m][schm["test"]]))
        corr = float(np.corrcoef(res_base, f25["test"][m][~schm["test"]] - y_t32)[0, 1])
        b_k = float((f25["kag"][m][~schm["kag"]] - base_cal["kag"][~schm["kag"]]).mean())
        print(f"  {m:30s} | 32f: V1={r1:.5f} V2={r2:.5f} TE={rt:.5f} | SCH: V2={s2:.4f} TE={st:.4f} | resid_corr={corr:.4f} | KAG_d={b_k:+.5f}", flush=True)

    # 2. Strictly OOS Convex Blend Optimization (`val1 -> val2`, `val1+val2 -> test`, `val1+val2+test -> kag`)
    #    Separate optimal simplex for 32 non-SCHOOL families & SCHOOL!
    print("\n================ 2. STRICTLY OOS FOUNDATION BLEND (v24e + Chronos-2 + TabPFN v2) ================", flush=True)
    ns_models = [
        m
        for m in (
            "V25_Chronos2_Cov_Full",
            "V25_Chronos2_Cov_Recent2017",
            "V25_Chronos2_StoreCross_Full",
            "V25_TabPFN2_ByFam_Resid",
        )
        if m in avail
    ]
    sch_models = [
        m
        for m in ("V25_Chronos2_Cov_Full", "V25_Chronos2_StoreCross_Full", "V25_TabPFN2_SCHOOL_4Y")
        if m in avail
    ]

    def fit_simplex(X_tr, y_tr, max_foundation_tot=0.35, l2_reg=0.02):
        # col 0 = base_cal, cols 1.. = foundation models
        M = X_tr.shape[1]
        w0 = np.zeros(M, dtype=np.float64)
        w0[0] = 0.85
        if M > 1:
            w0[1:] = 0.15 / (M - 1)
        cons = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "ineq", "fun": lambda w: max_foundation_tot - np.sum(w[1:])},
        ]
        res = minimize(
            lambda w: float(np.mean((X_tr @ w - y_tr) ** 2) + l2_reg * np.sum((w[1:]) ** 2)),
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * M,
            constraints=cons,
            options={"ftol": 1e-9, "maxiter": 300},
        )
        w = np.clip(res.x, 0.0, 1.0)
        return w / w.sum()

    def build_matrix(t: str, mlist: list[str], mask: np.ndarray) -> np.ndarray:
        cols = [base_cal[t][mask]] + [f25[t][m][mask] for m in mlist]
        return np.column_stack(cols)

    best_out = {}
    for tr_tags, ev_tag in [(["val1"], "val2"), (["val1", "val2"], "test"), (["val1", "val2", "test"], "kag")]:
        # Non-SCHOOL 32fam weights
        X_ns_tr = np.vstack([build_matrix(t, ns_models, ~schm[t]) for t in tr_tags])
        y_ns_tr = np.concatenate([np.log1p(ys[t][~schm[t]]) for t in tr_tags])
        w_ns = fit_simplex(X_ns_tr, y_ns_tr, max_foundation_tot=0.35, l2_reg=0.01)

        # SCHOOL weights
        X_sc_tr = np.vstack([build_matrix(t, sch_models, schm[t]) for t in tr_tags])
        y_sc_tr = np.concatenate([np.log1p(ys[t][schm[t]]) for t in tr_tags])
        w_sc = fit_simplex(X_sc_tr, y_sc_tr, max_foundation_tot=0.45, l2_reg=0.01)

        pred_ev = np.zeros(len(dfs[ev_tag]), dtype=np.float64)
        pred_ev[~schm[ev_tag]] = build_matrix(ev_tag, ns_models, ~schm[ev_tag]) @ w_ns
        pred_ev[schm[ev_tag]] = build_matrix(ev_tag, sch_models, schm[ev_tag]) @ w_sc
        best_out[ev_tag] = np.clip(pred_ev, 0.0, 18.0)

        if ev_tag == "kag":
            print("  Final KAG 32fam weights:", dict(zip(["v24e"] + ns_models, [round(float(x), 4) for x in w_ns])), flush=True)
            print("  Final KAG SCHOOL weights:", dict(zip(["v24e"] + sch_models, [round(float(x), 4) for x in w_sc])), flush=True)

    r2_f = rmsle(ys["val2"], np.expm1(best_out["val2"]))
    rt_f = rmsle(ys["test"], np.expm1(best_out["test"]))
    m_f = 0.5 * (r2_f + rt_f)
    print(f"\n>>> [V25 FOUNDATION GRAND CHAMPION] VAL2={r2_f:.5f} ({r2_f-r2_0:+.5f}) | TEST={rt_f:.5f} ({rt_f-rt_0:+.5f}) | Mean={m_f:.5f} ({m_f-m0:+.5f}) <<<", flush=True)

    if args.export:
        ref_v19d_sales = pd.read_csv("submissions/submission_v19d_hybrid_opt.csv")["sales"].to_numpy(dtype=np.float64)
        ref_v18_sales = np.clip(pk_18, 0.0, None)
        audit_and_save(
            best_out["kag"],
            dfs["kag"],
            Path("submissions/submission_v25_foundation_champ.csv"),
            ref_v19d_sales,
            ref_v18_sales,
            meta={
                "variant": "v25_foundation_champ",
                "foundation_pillars": avail,
                "val2_rmsle": round(r2_f, 6),
                "test_rmsle": round(rt_f, 6),
                "mean_oos_rmsle": round(m_f, 6),
                "delta_vs_v24e": round(m_f - m0, 6),
            },
        )


if __name__ == "__main__":
    main()

"""Dump Thịnh's exact v23m (0.36596 LB) predictions for val1, val2, test, kag
aligned strictly to `shape_v7/ml_tang2_v6b/pp/ml/frames_ml.pkl` row order.
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd

from build_v20_submissions import apply_amp28dow, build_b28dow
from build_v21_submissions import V21_CORE_5
from build_v22_submissions import V22_BYFAM_4
from build_v23_submissions import load_all_v23_preds
from run_v24_meta_lab import apply_v23m_cal
from src.metrics import rmsle
from train_v9 import build_cutoffs
from train_v18_full4y_dpgbdt import fit_eval_robust_h2
from train_v19_breakthrough import V18_BASE_BRANCHES, V19_WINNING_CORE_7


def main() -> None:
    data_dir = Path("data")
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
    l18 = {
        "val1": np.mean([ps["val1"][b] for b in V18_BASE_BRANCHES], axis=0),
        "val2": np.log1p(p2_18),
        "test": np.log1p(pt_18),
        "kag": np.log1p(pk_18),
    }

    v23m = {}
    for t in ("val1", "val2", "test", "kag"):
        p19 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
        p21 = np.mean([ps[t][b] for b in V21_CORE_5], axis=0)
        v21h_32 = 0.72 * l18[t] + 0.06 * p19 + 0.22 * p21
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
        arr[m] = (
            0.26 * ps[t]["SCHOOL_LinearTree_V19"][m]
            + 0.24 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m]
            + 0.12 * ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m]
            + 0.38 * base_s
        )
        v23b_t = apply_amp28dow(arr, b28s[t], dfs[t], alpha=0.08, power=1.6, cap=0.28)
        v23m[t] = apply_v23m_cal(v23b_t, dfs[t])
        if t in ys:
            print(f"  {t:4s} v23m RMSLE = {rmsle(ys[t], np.expm1(v23m[t])):.6f}", flush=True)

    # Align strictly to frames_ml.pkl row order for val1, val2, test, kag
    fr = pickle.load(open("shape_v7/ml_tang2_v6b/pp/ml/frames_ml.pkl", "rb"))["frames"]
    out_dir = Path("shape_v7/v23m_aligned")
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in ("val1", "val2", "test", "kag"):
        f = fr[t][0].reset_index(drop=True)
        src = dfs[t][["date", "store_nbr", "family"]].copy()
        src["date"] = pd.to_datetime(src["date"])
        src["v23m"] = v23m[t]
        m = f[["date", "store_nbr", "family"]].merge(src, on=["date", "store_nbr", "family"], how="left")
        vals = m["v23m"].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all() and len(vals) == len(f), f"NaN/len mismatch on {t}"
        np.save(out_dir / f"v23m_{t}.npy", vals)
        if t in ys:
            print(f"  aligned {t:4s} RMSLE vs frames_ml.ly = {np.sqrt(np.mean((f['ly'].to_numpy() - np.maximum(vals, 0))**2)):.6f}")

    # Cross-check aligned kag vs submitted submission_v23m_break365_clean.csv!
    _, D, _ = pickle.load(open("shape_v7/ml_tang2_v6b/repro_cache.pkl", "rb"))
    cache_ids = D["kag"]["id"].to_numpy(dtype=np.int64)
    sub = pd.read_csv("submissions/submission_v23m_break365_clean.csv", float_precision="round_trip").set_index("id")
    ref_log = np.log1p(sub.loc[cache_ids, "sales"].to_numpy(dtype=np.float64))
    aligned_kag = np.load(out_dir / "v23m_kag.npy")
    err = float(np.abs(ref_log - np.maximum(aligned_kag, 0.0)).max())
    print(f"  [VERIFY] aligned kag vs submission_v23m_break365_clean.csv max|dlog| = {err:.2e}")
    assert err < 1e-6, f"v23m kag alignment mismatch: {err}"


if __name__ == "__main__":
    main()

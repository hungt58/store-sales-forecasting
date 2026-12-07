"""Sprint v24 Zero-Retrain Grandmaster Meta-Stacking Lab across ALL 70 cached models (v9..v23)!

Strictly OOS protocol:
  - Fit Level-2 models on VAL1 -> evaluate on VAL2
  - Fit Level-2 models on VAL1 + VAL2 -> evaluate on TEST
  - Fit Level-2 models on VAL1 + VAL2 + TEST -> export KAG
Tests 4 genuinely distinct zero-retrain breakthroughs on top of `v23m` (0.36596 LB):
  1. Complete 70-model Wing Upgrade (adding `v17_clean` + `v21_wing_repaired` + `ByFamV21_Scaled_CatBoost_4Y`)
  2. Trimmed / Median / Robust Cross-Model Meta-Features across all 70 models
  3. Level-2 Residual Meta-Stackers (`Meta-Ridge`, `Meta-LGBM`, `Meta-CatBoost`) predicting `y - v23m`
  4. Multi-Scale De-Shrinkage (`b14/b28/b56dow`) + 3-Cutoff Secular & Saturation Calibration!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from build_v20_submissions import apply_amp28dow, audit_and_save, build_b28dow
from build_v21_submissions import V21_CORE_5, V21_WING_BRANCHES, build_b56dow
from build_v22_submissions import V22_BYFAM_4, V22_NEURAL_2
from build_v23_submissions import load_all_v23_preds
from src.metrics import rmsle
from train_v9 import build_cutoffs
from train_v18_full4y_dpgbdt import fit_eval_robust_h2
from train_v19_breakthrough import V18_BASE_BRANCHES, V19_WINNING_CORE_7


def load_all_70_models(tags=("val1", "val2", "test", "kag")) -> tuple[dict[str, dict[str, np.ndarray]], list[str]]:
    """Load EVERY complete 4-cutoff model across cache_v9..cache_v23 (averaging multi-seed groups)."""
    out = {t: {} for t in tags}
    names = []
    for v in range(9, 24):
        d = Path(f"submissions/cache_v{v}")
        if not d.exists():
            continue
        by_name: dict[str, set[str]] = {}
        for f in d.glob("*.npy"):
            parts = f.name[:-4].split("_", 1)
            if len(parts) == 2 and parts[0] in tags:
                by_name.setdefault(parts[1], set()).add(parts[0])
        comp = sorted([m for m, ts in by_name.items() if ts == set(tags)])
        grouped: dict[str, list[str]] = {}
        for m in comp:
            if any(x in m for x in ("p_open", "full_tx", "StoreDayLevel")):
                continue
            if "_s" in m and m.rsplit("_s", 1)[1].isdigit():
                base = m.rsplit("_s", 1)[0]
                grouped.setdefault(base, []).append(m)
            else:
                grouped[m] = [m]
        for base, members in sorted(grouped.items()):
            key = f"v{v}_{base}"
            names.append(key)
            for t in tags:
                out[t][key] = np.mean([np.load(d / f"{t}_{m}.npy") for m in members], axis=0)
    return out, names


def build_recent_stats(tr_df: pd.DataFrame, fu_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Fast origin-safe recent 7d/14d/28d/56d & zero-rate stats for Level-2 meta-features."""
    tr = tr_df[["date", "store_nbr", "family", "sales", "onpromotion"]].copy()
    tr["date"] = pd.to_datetime(tr["date"])
    last_d = tr["date"].max()
    sub56 = tr[tr["date"] > last_d - pd.Timedelta(days=56)].copy()
    sub56["log_s"] = np.log1p(np.clip(sub56["sales"].to_numpy(dtype=np.float64), 0.0, None))
    sub28 = sub56[sub56["date"] > last_d - pd.Timedelta(days=28)]
    sub14 = sub28[sub28["date"] > last_d - pd.Timedelta(days=14)]
    sub7 = sub14[sub14["date"] > last_d - pd.Timedelta(days=7)]

    keys = list(zip(fu_df["store_nbr"], fu_df["family"]))
    m7 = sub7.groupby(["store_nbr", "family"])["log_s"].mean()
    m14 = sub14.groupby(["store_nbr", "family"])["log_s"].mean()
    m28 = sub28.groupby(["store_nbr", "family"])["log_s"].mean()
    m56 = sub56.groupby(["store_nbr", "family"])["log_s"].mean()
    z28 = sub28.groupby(["store_nbr", "family"])["sales"].apply(lambda s: float((s == 0).mean()))
    p28 = sub28.groupby(["store_nbr", "family"])["onpromotion"].mean()

    a28 = np.array([m28.get(k, 0.0) for k in keys], dtype=np.float64)
    a56 = np.array([m56.get(k, 0.0) for k in keys], dtype=np.float64)
    return {
        "m7": np.array([m7.get(k, a28[i]) for i, k in enumerate(keys)], dtype=np.float64),
        "m14": np.array([m14.get(k, a28[i]) for i, k in enumerate(keys)], dtype=np.float64),
        "m28": a28,
        "m56": a56,
        "z28": np.array([z28.get(k, 0.0) for k in keys], dtype=np.float64),
        "p28": np.array([p28.get(k, 0.0) for k in keys], dtype=np.float64),
    }


def apply_v23m_cal(p: np.ndarray, fu_df: pd.DataFrame, th=0.90, sh=0.04, mega1000=0.110, ha_damp=0.075, sch_lift=0.055) -> np.ndarray:
    q = p.copy()
    fam = fu_df["family"].to_numpy()
    m_ns = fam != "SCHOOL AND OFFICE SUPPLIES"
    w = np.clip(1.0 - q / th, 0.0, 1.0)
    q = np.clip(q * (1.0 - sh * w), 0.0, 18.0)
    st_tot = fu_df.groupby(["date", "store_nbr"])["onpromotion"].transform("sum").to_numpy()
    m_mega = (st_tot > 1000) & m_ns
    q[m_mega] = np.clip(q[m_mega] - mega1000, 0.0, 18.0)
    m_ha = (fam == "HOME APPLIANCES") & (q > 0.05)
    q[m_ha] = np.clip(q[m_ha] - ha_damp * np.clip(q[m_ha] / 0.5, 0.0, 1.0), 0.0, 18.0)
    m_sc = (fam == "SCHOOL AND OFFICE SUPPLIES") & (q > 0.30)
    q[m_sc] = np.clip(q[m_sc] + sch_lift * np.clip(q[m_sc] / 2.5, 0.0, 1.0), 0.0, 18.0)
    return q


def main() -> None:
    t0 = time.perf_counter()
    data_dir = Path("data")
    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 24)}
    cutoffs = build_cutoffs(data_dir)
    stores_meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr")
    stores_order = np.array(sorted(stores_meta.index.unique()))

    all70, all70_names = load_all_70_models()
    print(f"Loaded {len(all70_names)} complete 4-cutoff models in {time.perf_counter()-t0:.1f}s", flush=True)

    ps, sdls, dfs, trs, ys, schm, b28s, b56s, low_rate, rstats = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    for spec in cutoffs:
        t = spec["tag"]
        trs[t], dfs[t] = spec["train_df"], spec["future_df"]
        ps[t], sdls[t] = load_all_v23_preds(t, caches)
        schm[t] = dfs[t]["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        b28s[t] = build_b28dow(trs[t], dfs[t])
        b56s[t] = build_b56dow(trs[t], dfs[t])
        rstats[t] = build_recent_stats(trs[t], dfs[t])
        if "sales" in dfs[t].columns:
            ys[t] = dfs[t]["sales"].to_numpy(dtype=np.float64)
        sub = trs[t][trs[t]["date"] >= "2017-01-01"]
        fr = sub.groupby("family")["sales"].apply(lambda s: float((s <= 15.0).mean()))
        low_rate[t] = dfs[t]["family"].map(fr).to_numpy(dtype=np.float64)

    # Fit v18_H2 & v21_wing_H2 & v17_clean wing!
    _, p2_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    _, pt_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"])
    l18 = {
        "val1": np.mean([ps["val1"][b] for b in V18_BASE_BRANCHES], axis=0),
        "val2": np.log1p(p2_18),
        "test": np.log1p(pt_18),
        "kag": np.log1p(pk_18),
    }

    _, p2_w21, *_ = fit_eval_robust_h2(V21_WING_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    _, pt_w21, *_ = fit_eval_robust_h2(V21_WING_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_w21, *_ = fit_eval_robust_h2(V21_WING_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"])
    lw21 = {
        "val1": np.mean([ps["val1"][b] for b in V21_WING_BRANCHES], axis=0),
        "val2": np.log1p(p2_w21),
        "test": np.log1p(pt_w21),
        "kag": np.log1p(pk_w21),
    }

    # Build exact v23b and v23m (0.36596 LB!)
    v23b, v23m = {}, {}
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
        arr[m] = 0.26*ps[t]["SCHOOL_LinearTree_V19"][m] + 0.24*ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m] + 0.12*ps[t]["SCHOOL_V23_DualAnchorNet_MS12"][m] + 0.38*base_s
        v23b[t] = apply_amp28dow(arr, b28s[t], dfs[t], alpha=0.08, power=1.6, cap=0.28)
        v23m[t] = apply_v23m_cal(v23b[t], dfs[t])

    r1_m, r2_m, rt_m = [rmsle(ys[t], np.expm1(v23m[t])) for t in ("val1", "val2", "test")]
    mm = 0.5 * (r2_m + rt_m)
    print(f"\n[REF v23m (0.36596 LB)] V1={r1_m:.5f} | V2={r2_m:.5f} TE={rt_m:.5f} | Mean={mm:.5f}", flush=True)

    # =========================================================================
    # 1. AUDIT UNUSED MODELS IN CACHE_V17 / V21 / V22 / V23 AGAINST v23m!
    # =========================================================================
    print("\n================ 1. BEST UNUSED CACHED MODELS (BY ADDITIVE 5% LIFT ON v23m) ================", flush=True)
    unused_checks = [
        ("v17_Neural_HurdleClean", all70["val2"]["v17_Neural_HurdleClean"], all70["test"]["v17_Neural_HurdleClean"]),
        ("v17_Neural_HurdleMatchedClean", all70["val2"]["v17_Neural_HurdleMatchedClean"], all70["test"]["v17_Neural_HurdleMatchedClean"]),
        ("v17_Neural_TxOilCrossFamClean", all70["val2"]["v17_Neural_TxOilCrossFamClean"], all70["test"]["v17_Neural_TxOilCrossFamClean"]),
        ("v21_ByFamV21_Repaired_Scaled_CatBoost_4Y", all70["val2"]["v21_ByFamV21_Repaired_Scaled_CatBoost_4Y"], all70["test"]["v21_ByFamV21_Repaired_Scaled_CatBoost_4Y"]),
        ("v21_ByFamV21_Repaired_Scaled_LGBM_4Y", all70["val2"]["v21_ByFamV21_Repaired_Scaled_LGBM_4Y"], all70["test"]["v21_ByFamV21_Repaired_Scaled_LGBM_4Y"]),
        ("v21_ByFamV21_Repaired_Scaled_XGB_4Y", all70["val2"]["v21_ByFamV21_Repaired_Scaled_XGB_4Y"], all70["test"]["v21_ByFamV21_Repaired_Scaled_XGB_4Y"]),
        ("v21_V21_FactorClean", all70["val2"]["v21_V21_FactorClean"], all70["test"]["v21_V21_FactorClean"]),
        ("v21_V21_HFV2_Full4Y", all70["val2"]["v21_V21_HFV2_Full4Y"], all70["test"]["v21_V21_HFV2_Full4Y"]),
        ("v21_V21_HFV2_Full4Y_Huber", all70["val2"]["v21_V21_HFV2_Full4Y_Huber"], all70["test"]["v21_V21_HFV2_Full4Y_Huber"]),
        ("v22_V22_StoreDecomp_HolPromo", all70["val2"]["v22_V22_StoreDecomp_HolPromo"], all70["test"]["v22_V22_StoreDecomp_HolPromo"]),
        ("v22_V22_TxCrossFam_HolPromo", all70["val2"]["v22_V22_TxCrossFam_HolPromo"], all70["test"]["v22_V22_TxCrossFam_HolPromo"]),
        ("v23_V23_Recent2017_Resid_CatBoost", all70["val2"]["v23_V23_Recent2017_Resid_CatBoost"], all70["test"]["v23_V23_Recent2017_Resid_CatBoost"]),
        ("v23_V23_Recent2017_Resid_LGBM", all70["val2"]["v23_V23_Recent2017_Resid_LGBM"], all70["test"]["v23_V23_Recent2017_Resid_LGBM"]),
        ("lw21 (Repaired V21 Wing H2)", lw21["val2"], lw21["test"]),
    ]
    for nm, p2_u, pt_u in unused_checks:
        m2_ns, mt_ns = ~schm["val2"], ~schm["test"]
        b2 = v23m["val2"].copy(); b2[m2_ns] = 0.94 * b2[m2_ns] + 0.06 * p2_u[m2_ns]
        bt = v23m["test"].copy(); bt[mt_ns] = 0.94 * bt[mt_ns] + 0.06 * pt_u[mt_ns]
        r2, rt = rmsle(ys["val2"], np.expm1(b2)), rmsle(ys["test"], np.expm1(bt))
        m23 = 0.5 * (r2 + rt)
        print(f"  +6% {nm:42s} | V2={r2:.5f}({r2-r2_m:+.5f}) TE={rt:.5f}({rt-rt_m:+.5f}) M={m23:.5f}({m23-mm:+.5f})", flush=True)

    # =========================================================================
    # 2. ROBUST TRIMMED-MEAN / MEDIAN / POWER-MEAN BLENDING ACROSS ALL STRONG MODELS!
    # =========================================================================
    print("\n================ 2. ROBUST TRIMMED / MEDIAN / QUANTILE CROSS-MODEL BLEND ================", flush=True)
    # Build matrix of all 50+ non-SCHOOL-specialist models for each cutoff!
    gen_keys = [k for k in all70_names if "SCHOOL_" not in k and "StructSplineFactor" not in k]
    M_mat = {t: np.vstack([all70[t][k] for k in gen_keys]) for t in ("val1", "val2", "test", "kag")}  # (K, N)
    med_all = {t: np.median(M_mat[t], axis=0) for t in M_mat}
    q25_all = {t: np.percentile(M_mat[t], 25, axis=0) for t in M_mat}
    q75_all = {t: np.percentile(M_mat[t], 75, axis=0) for t in M_mat}
    std_all = {t: np.std(M_mat[t], axis=0) for t in M_mat}
    # 15% trimmed mean across all general models!
    def _tmean(arr, frac=0.15):
        s = np.sort(arr, axis=0)
        k = max(1, int(arr.shape[0] * frac))
        return s[k:-k].mean(axis=0)
    tmean_all = {t: _tmean(M_mat[t], 0.15) for t in M_mat}

    for lbl, alt in [("Median(60 models)", med_all), ("TrimMean15(60 models)", tmean_all), ("MidQuartile 0.5*(q25+q75)", {t: 0.5*(q25_all[t]+q75_all[t]) for t in M_mat})]:
        for alpha in (0.05, 0.10, 0.15):
            r2 = rmsle(ys["val2"], np.expm1((1-alpha)*v23m["val2"] + alpha*alt["val2"]))
            rt = rmsle(ys["test"], np.expm1((1-alpha)*v23m["test"] + alpha*alt["test"]))
            m23 = 0.5*(r2+rt)
            print(f"  {1-alpha:.2f}*v23m + {alpha:.2f}*{lbl:26s} | V2={r2:.5f}({r2-r2_m:+.5f}) TE={rt:.5f}({rt-rt_m:+.5f}) M={m23:.5f}({m23-mm:+.5f})", flush=True)

    # =========================================================================
    # 3. LEVEL-2 RESIDUAL META-STACKERS (META-RIDGE + META-LGBM + META-CATBOOST)
    #    STRICTLY OOS: train VAL1 -> eval VAL2; train VAL1+VAL2 -> eval TEST!
    # =========================================================================
    print("\n================ 3. STRICTLY OOS LEVEL-2 RESIDUAL META-STACKERS (y - v23m) ================", flush=True)
    fams_list = sorted(dfs["val2"]["family"].unique())
    fam_to_id = {f: i for i, f in enumerate(fams_list)}
    s_type_map = pd.Categorical(stores_meta["type"]).codes
    st_type_dict = dict(zip(stores_meta.index, s_type_map))
    s_map = {int(s): i for i, s in enumerate(stores_order)}

    def build_meta_X(t: str) -> np.ndarray:
        fu = dfs[t]
        base = v23m[t]
        dt = pd.to_datetime(fu["date"])
        h = ((dt - dt.min()).dt.days + 1).to_numpy(dtype=np.float32)
        dow = dt.dt.dayofweek.to_numpy(dtype=np.float32)
        dom = dt.dt.day.to_numpy(dtype=np.float32)
        st_tot = fu.groupby(["date", "store_nbr"])["onpromotion"].transform("sum").to_numpy(dtype=np.float32)
        fam_p = np.log1p(np.clip(fu["onpromotion"].to_numpy(dtype=np.float32), 0.0, None))
        rs = rstats[t]

        # Store-Day Level discrepancy vs bottom-up v23m
        d_map = {d: i for i, d in enumerate(sorted(fu["date"].unique()))}
        d_i = fu["date"].map(d_map).to_numpy()
        s_i = fu["store_nbr"].map(s_map).to_numpy()
        m32 = ~schm[t]
        bu_s = np.zeros_like(sdls[t], dtype=np.float64)
        bu_c = np.zeros_like(sdls[t], dtype=np.float64)
        np.add.at(bu_s, (d_i[m32], s_i[m32]), base[m32])
        np.add.at(bu_c, (d_i[m32], s_i[m32]), 1.0)
        sdl_diff = (sdls[t] - bu_s / np.maximum(1.0, bu_c))[d_i, s_i]

        # Orthogonal pillar deltas vs v23m
        p17c = np.mean([all70[t][k] for k in ("v17_Neural_HurdleClean", "v17_Neural_HurdleMatchedClean", "v17_Neural_TxOilCrossFamClean")], axis=0)
        p19 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
        p21 = np.mean([ps[t][b] for b in V21_CORE_5], axis=0)
        p22b = np.mean([ps[t][b] for b in V22_BYFAM_4], axis=0)
        p22n = np.mean([ps[t][b] for b in V22_NEURAL_2], axis=0)
        p21cb = all70[t]["v21_ByFamV21_Repaired_Scaled_CatBoost_4Y"]
        p21xgb = all70[t]["v21_ByFamV21_Repaired_Scaled_XGB_4Y"]
        p21fc = all70[t]["v21_V21_FactorClean"]
        p23bdc = ps[t]["V23_BayesDiscreteCount_MS4"]
        p23wn = ps[t]["V23_WaveNetSeq91_MS4"]
        p23rcb = ps[t]["V23_Recent2017_Resid_CatBoost"]
        p23rlg = ps[t]["V23_Recent2017_Resid_LGBM"]
        p23ss = ps[t]["V23_StructSplineFactor_MS4"]

        skew = (M_mat[t].mean(axis=0) - med_all[t]) / (std_all[t] + 0.01)
        iqr = q75_all[t] - q25_all[t]
        frac_lt01 = (M_mat[t] < 0.10).mean(axis=0)

        X = np.column_stack([
            base,
            l18[t] - base, lw21[t] - base, p17c - base,
            p19 - base, p21 - base, p22b - base, p22n - base,
            p21cb - base, p21xgb - base, p21fc - base,
            p23bdc - base, p23wn - base, p23rcb - base, p23rlg - base, p23ss - base,
            med_all[t] - base, tmean_all[t] - base, q25_all[t] - base, q75_all[t] - base,
            std_all[t], iqr, skew, frac_lt01,
            base - b28s[t], base - b56s[t], b28s[t] - b56s[t],
            rs["m7"] - rs["m28"], rs["m14"] - rs["m56"], rs["z28"], low_rate[t],
            sdl_diff,
            fam_p, fam_p - np.log1p(rs["p28"]), np.log1p(st_tot), (st_tot > 1000).astype(np.float32),
            h, dow, dom, ((dom == 15) | (dom >= 30)).astype(np.float32),
            fu["family"].map(fam_to_id).to_numpy(dtype=np.float32),
            fu["store_nbr"].map(st_type_dict).to_numpy(dtype=np.float32),
            schm[t].astype(np.float32),
        ]).astype(np.float32)
        return X

    Xm = {t: build_meta_X(t) for t in ("val1", "val2", "test", "kag")}
    ym = {t: (np.log1p(ys[t]) - v23m[t]).astype(np.float32) for t in ("val1", "val2", "test")}

    # Evaluate 3 heavily regularized Level-2 Residual Meta-Stackers strictly OOS (on non-SCHOOL & ALL)!
    # A. Meta-Ridge
    for alpha in (5000.0, 20000.0, 80000.0):
        outs = {}
        for tr_tags, ev_tag in [(["val1"], "val2"), (["val1", "val2"], "test")]:
            X_tr = np.vstack([Xm[t] for t in tr_tags])
            y_tr = np.concatenate([ym[t] for t in tr_tags])
            sc = StandardScaler()
            rd = Ridge(alpha=alpha)
            rd.fit(np.clip(sc.fit_transform(X_tr), -6, 6), y_tr)
            d_ev = np.clip(rd.predict(np.clip(sc.transform(Xm[ev_tag]), -6, 6)), -0.15, 0.15)
            outs[ev_tag] = rmsle(ys[ev_tag], np.expm1(np.clip(v23m[ev_tag] + d_ev, 0.0, 18.0)))
        m23 = 0.5 * (outs["val2"] + outs["test"])
        print(f"  Meta-Ridge (alpha={alpha:7.0f})       | V2={outs['val2']:.5f}({outs['val2']-r2_m:+.5f}) TE={outs['test']:.5f}({outs['test']-rt_m:+.5f}) M={m23:.5f}({m23-mm:+.5f})", flush=True)

    # B. Meta-LGBM (ultra-shallow depth=3, min_child=400, strong L2)
    meta_lgb_preds = {}
    for n_est, lr_m, lam in [(120, 0.02, 80.0), (200, 0.015, 150.0), (150, 0.015, 250.0)]:
        outs = {}
        for tr_tags, ev_tag in [(["val1"], "val2"), (["val1", "val2"], "test"), (["val1", "val2", "test"], "kag")]:
            X_tr = np.vstack([Xm[t] for t in tr_tags])
            y_tr = np.concatenate([ym[t] for t in tr_tags])
            m_l = LGBMRegressor(
                objective="regression", n_estimators=n_est, learning_rate=lr_m,
                max_depth=3, num_leaves=7, min_child_samples=400,
                subsample=0.75, subsample_freq=1, colsample_bytree=0.70,
                reg_alpha=5.0, reg_lambda=lam, random_state=2401, n_jobs=16, verbose=-1,
            )
            m_l.fit(X_tr, y_tr)
            d_ev = np.clip(m_l.predict(Xm[ev_tag]), -0.18, 0.18)
            meta_lgb_preds[(n_est, lam, ev_tag)] = d_ev
            if ev_tag in ys:
                outs[ev_tag] = rmsle(ys[ev_tag], np.expm1(np.clip(v23m[ev_tag] + d_ev, 0.0, 18.0)))
        m23 = 0.5 * (outs["val2"] + outs["test"])
        print(f"  Meta-LGBM (n={n_est:3d}, lam={lam:5.0f})      | V2={outs['val2']:.5f}({outs['val2']-r2_m:+.5f}) TE={outs['test']:.5f}({outs['test']-rt_m:+.5f}) M={m23:.5f}({m23-mm:+.5f})", flush=True)

    # C. Meta-CatBoost (oblivious trees depth=4, heavy L2)
    meta_cb_preds = {}
    for iters, l2_c in [(250, 80.0), (350, 150.0)]:
        outs = {}
        for tr_tags, ev_tag in [(["val1"], "val2"), (["val1", "val2"], "test"), (["val1", "val2", "test"], "kag")]:
            X_tr = np.vstack([Xm[t] for t in tr_tags])
            y_tr = np.concatenate([ym[t] for t in tr_tags])
            cb = CatBoostRegressor(
                loss_function="RMSE", iterations=iters, learning_rate=0.02,
                depth=4, l2_leaf_reg=l2_c, random_seed=2411, thread_count=8, verbose=0,
            )
            cb.fit(X_tr, y_tr)
            d_ev = np.clip(cb.predict(Xm[ev_tag]), -0.18, 0.18)
            meta_cb_preds[(iters, l2_c, ev_tag)] = d_ev
            if ev_tag in ys:
                outs[ev_tag] = rmsle(ys[ev_tag], np.expm1(np.clip(v23m[ev_tag] + d_ev, 0.0, 18.0)))
        m23 = 0.5 * (outs["val2"] + outs["test"])
        print(f"  Meta-CatBoost (it={iters:3d}, l2={l2_c:5.0f}) | V2={outs['val2']:.5f}({outs['val2']-r2_m:+.5f}) TE={outs['test']:.5f}({outs['test']-rt_m:+.5f}) M={m23:.5f}({m23-mm:+.5f})", flush=True)

    # D. Blend of shrunk Meta-LGBM + Meta-CatBoost residual!
    print("\n================ 4. SHRUNK LEVEL-2 META-RESIDUAL BLEND (CONSERVATIVE OOS) ================", flush=True)
    for w_meta in (0.25, 0.40, 0.55, 0.70):
        d2 = 0.5 * meta_lgb_preds[(150, 250.0, "val2")] + 0.5 * meta_cb_preds[(350, 150.0, "val2")]
        dt_p = 0.5 * meta_lgb_preds[(150, 250.0, "test")] + 0.5 * meta_cb_preds[(350, 150.0, "test")]
        dk = 0.5 * meta_lgb_preds[(150, 250.0, "kag")] + 0.5 * meta_cb_preds[(350, 150.0, "kag")]
        r2 = rmsle(ys["val2"], np.expm1(np.clip(v23m["val2"] + w_meta * d2, 0.0, 18.0)))
        rt = rmsle(ys["test"], np.expm1(np.clip(v23m["test"] + w_meta * dt_p, 0.0, 18.0)))
        m23 = 0.5 * (r2 + rt)
        print(f"  v23m + {w_meta:.2f}*MetaResid(LGB+CB)     | V2={r2:.5f}({r2-r2_m:+.5f}) TE={rt:.5f}({rt-rt_m:+.5f}) M={m23:.5f}({m23-mm:+.5f}) | KAG d_mean={float((w_meta*dk).mean()):+.5f} rmsd={float(np.sqrt(np.mean((w_meta*dk)**2))):.4f}", flush=True)

    print(f"\n[Done in {time.perf_counter()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()

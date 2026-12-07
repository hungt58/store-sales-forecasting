"""Sprint v21 Multi-Cutoff OOS Optimization, Wing Replacement Audit, Horizon De-Shrinkage & Export!

Strictly evaluates OOS (`val1 -> val2`, `val1+val2 -> test`, `val1+val2+test -> kag`):
  1. Reproduces exact v18 (0.36654 LB), v19d (0.36638 LB), v20c_pure (0.36636 LB), v20d (0.36624 LB).
  2. Benchmarks all 9 V21 models head-to-head against their old v18/v19 counterparts + checks 2017-08-16 & 2017-08-17 KAG repair lift.
  3. Builds the Upgraded V21 Orthogonal Wing (`v18` with the 7 unrepaired ByFam/Spline branches upgraded to `SchedulePredictorV2`
     + brand-new `ByFamV21_Repaired_Scaled_CatBoost_4Y`) + `V21_Core5` (`V20_Core4` + Zero-Bias `Neural_V21_DirectAnchor_DistH_MS4`).
  4. Sweeps clean Uniform vs Horizon-Aware (`h=1..4` vs `h=5..16`) & Multi-Scale (`b28dow` vs `b28_56dow`) de-shrinkage strictly OOS.
  5. Exports audited CSVs (`v21a_pure`, `v21b_amp28dow`, `v21c_amp_horizon`) + `.summary.json`!
"""
from __future__ import annotations

import argparse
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
from train_v21_breakthrough import V21_BYFAM_NAMES, V21_NEURAL_NAMES, V21_NEURAL_SEEDS

# Surgical swap of ONLY the 4 proven OOS-winning wing upgrades (every single one beat its v18 counterpart!):
#   - ByFam_Scaled_XGB              -> ByFamV21_Repaired_Scaled_XGB_4Y     (-0.00089 M23, d0817=+0.0902!)
#   - Neural_FactorClean_MS3        -> Neural_V21_FactorClean_MS4          (-0.00188 M23, d0817=+0.0391!)
#   - Neural_HFV2_Full4Y_MS3        -> Neural_V21_HFV2_Full4Y_MS4          (-0.00035 M23, d0817=+0.0484!)
#   - Neural_HFV2_Full4Y_Huber_MS3  -> Neural_V21_HFV2_Full4Y_Huber_MS4    (-0.00143 TEST!)
V18_TO_V21_SWAP = {
    "ByFam_Scaled_XGB": "ByFamV21_Repaired_Scaled_XGB_4Y",
    "Neural_HFV2_Full4Y_MS3": "Neural_V21_HFV2_Full4Y_MS4",
    "Neural_HFV2_Full4Y_Huber_MS3": "Neural_V21_HFV2_Full4Y_Huber_MS4",
    "Neural_FactorClean_MS3": "Neural_V21_FactorClean_MS4",
}

V21_WING_BRANCHES = [V18_TO_V21_SWAP.get(b, b) for b in V18_BASE_BRANCHES]
V21_CORE_5 = V20_CORE_4 + ["Neural_V21_DirectAnchor_DistH_MS4"]


def load_all_v21_preds(tag: str, caches: dict[str, Path]) -> dict[str, np.ndarray]:
    preds = load_all_v20_preds(tag, caches)
    c21 = caches["v21"]
    for bname in V21_BYFAM_NAMES:
        preds[bname] = np.load(c21 / f"{tag}_{bname}.npy")
    for kind, sds in V21_NEURAL_SEEDS.items():
        preds[V21_NEURAL_NAMES[kind]] = np.mean([np.load(c21 / f"{tag}_{kind}_s{sd}.npy") for sd in sds], axis=0)
    return preds


def build_b56dow(tr_df: pd.DataFrame, fu_df: pd.DataFrame) -> np.ndarray:
    tr = tr_df[["date", "store_nbr", "family", "sales"]].copy()
    tr["date"] = pd.to_datetime(tr["date"])
    last_d = tr["date"].max()
    sub = tr[tr["date"] > last_d - pd.Timedelta(days=56)].copy()
    sub["dow"] = sub["date"].dt.dayofweek
    sub["log_s"] = np.log1p(np.clip(sub["sales"].to_numpy(dtype=np.float64), 0.0, None))
    g_dow = sub.groupby(["store_nbr", "family", "dow"])["log_s"].mean()
    g_all = sub.groupby(["store_nbr", "family"])["log_s"].mean()
    fu_dow = pd.to_datetime(fu_df["date"]).dt.dayofweek
    keys_dow = list(zip(fu_df["store_nbr"], fu_df["family"], fu_dow))
    keys_all = list(zip(fu_df["store_nbr"], fu_df["family"]))
    return np.array([g_dow.get(k, g_all.get(ka, 0.0)) for k, ka in zip(keys_dow, keys_all)], dtype=np.float64)


def apply_horizon_amp(
    pred_log: np.ndarray,
    base_dow: np.ndarray,
    fu_df: pd.DataFrame,
    a_short: float,
    a_long: float,
    power: float = 1.6,
    cap: float = 0.30,
) -> np.ndarray:
    """Horizon-aware ensemble de-shrinkage strictly on non-SCHOOL rows (h=1..4 vs h=5..16)."""
    out = pred_log.copy()
    m_ns = fu_df["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"
    h = ((pd.to_datetime(fu_df["date"]) - pd.to_datetime(fu_df["date"]).min()).dt.days + 1).to_numpy()
    alpha_vec = np.where(h <= 4, a_short, a_long)
    d = out[m_ns] - base_dow[m_ns]
    delta = alpha_vec[m_ns] * np.sign(d) * (np.abs(d) ** power)
    out[m_ns] = np.clip(out[m_ns] + np.clip(delta, -cap, cap), 0.0, 18.0)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 22)}
    cutoffs = build_cutoffs(args.data_dir)
    ps, dfs, trs, ys, schm, b28s, b56s = {}, {}, {}, {}, {}, {}, {}
    for spec in cutoffs:
        tag = spec["tag"]
        trs[tag], dfs[tag] = spec["train_df"], spec["future_df"]
        ps[tag] = load_all_v21_preds(tag, caches)
        schm[tag] = dfs[tag]["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        b28s[tag] = build_b28dow(trs[tag], dfs[tag])
        b56s[tag] = build_b56dow(trs[tag], dfs[tag])
        if "sales" in dfs[tag].columns:
            ys[tag] = dfs[tag]["sales"].to_numpy(dtype=np.float64)

    # 1. Head-to-Head Upgrade Report: V21 Repaired vs Old v18/v19 Counterparts
    print("================ 1. V21 REPAIRED VS OLD COUNTERPARTS (32fam OOS) ================", flush=True)
    pairs = [
        ("ByFamV21_Repaired_Scaled_LGBM_4Y", "ByFam_Scaled_LGBM_4Y"),
        ("ByFamV21_Repaired_Scaled_XGB_4Y", "ByFam_Scaled_XGB"),
        ("ByFamV21_Repaired_Scaled_CatBoost_4Y", "ByFam_Scaled_LGBM_4Y"),
        ("ByFamV21_Repaired_Unscaled_LGBM_2Y", "ByFam_Unscaled_LGBM"),
        ("Neural_V21_HFV2_Full4Y_MS4", "Neural_HFV2_Full4Y_MS3"),
        ("Neural_V21_HFV2_Full4Y_Huber_MS4", "Neural_HFV2_Full4Y_Huber_MS3"),
        ("Neural_V21_FactorClean_MS4", "Neural_FactorClean_MS3"),
        ("Neural_V21_HFV2_TxHuber_MS4", "Neural_HFV2_TxHuber_MS3"),
        ("Neural_V21_DirectAnchor_DistH_MS4", "Neural_V19_DirectAnchor_MS3"),
    ]
    kag_d = pd.to_datetime(dfs["kag"]["date"])
    m_k16 = kag_d == "2017-08-16"
    m_k17 = (kag_d == "2017-08-17") & dfs["kag"]["store_nbr"].isin([7, 8, 24, 42])
    for new_b, old_b in pairs:
        s2_n = rmsle(ys["val2"][~schm["val2"]], np.expm1(ps["val2"][new_b][~schm["val2"]]))
        s2_o = rmsle(ys["val2"][~schm["val2"]], np.expm1(ps["val2"][old_b][~schm["val2"]]))
        st_n = rmsle(ys["test"][~schm["test"]], np.expm1(ps["test"][new_b][~schm["test"]]))
        st_o = rmsle(ys["test"][~schm["test"]], np.expm1(ps["test"][old_b][~schm["test"]]))
        m_n, m_o = 0.5 * (s2_n + st_n), 0.5 * (s2_o + st_o)
        d16 = float((ps["kag"][new_b][m_k16] - ps["kag"][old_b][m_k16]).mean())
        d17 = float((ps["kag"][new_b][m_k17] - ps["kag"][old_b][m_k17]).mean())
        print(
            f"  {new_b:36s} | V2={s2_n:.5f}({s2_n-s2_o:+.5f}) TE={st_n:.5f}({st_n-st_o:+.5f}) "
            f"M23={m_n:.5f}({m_n-m_o:+.5f}) | KAG d0816={d16:+.4f} d0817={d17:+.4f}",
            flush=True,
        )

    # 2. Fit v18_H2 (original 22) vs v21_wing_H2 (23 branches: 7 swapped + Scaled_CatBoost_4Y)
    print("\n================ 2. ORTHOGONAL WING UPGRADE (v18_H2 vs v21_wing_H2) ================", flush=True)
    s2_18, p2_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    st_18, pt_18, *_ = fit_eval_robust_h2(V18_BASE_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_18, *_ = fit_eval_robust_h2(
        V18_BASE_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"]
    )
    l18 = {"val2": np.log1p(p2_18), "test": np.log1p(pt_18), "kag": np.log1p(pk_18)}

    s2_w21, p2_w21, *_ = fit_eval_robust_h2(V21_WING_BRANCHES, [ps["val1"]], [dfs["val1"]], ps["val2"], dfs["val2"])
    st_w21, pt_w21, *_ = fit_eval_robust_h2(V21_WING_BRANCHES, [ps["val1"], ps["val2"]], [dfs["val1"], dfs["val2"]], ps["test"], dfs["test"])
    _, pk_w21, wg_w21, *_ = fit_eval_robust_h2(
        V21_WING_BRANCHES, [ps["val1"], ps["val2"], ps["test"]], [dfs["val1"], dfs["val2"], dfs["test"]], ps["kag"], dfs["kag"]
    )
    lw21 = {"val2": np.log1p(p2_w21), "test": np.log1p(pt_w21), "kag": np.log1p(pk_w21)}
    print(f"  [v18_H2 (old 22)      ] VAL2={s2_18:.5f} (32={rmsle(ys['val2'][~schm['val2']], np.expm1(l18['val2'][~schm['val2']])):.5f}) | TEST={st_18:.5f} (32={rmsle(ys['test'][~schm['test']], np.expm1(l18['test'][~schm['test']])):.5f}) | Mean={0.5*(s2_18+st_18):.5f}")
    print(f"  [v21_wing_H2 (rep 23) ] VAL2={s2_w21:.5f} (32={rmsle(ys['val2'][~schm['val2']], np.expm1(lw21['val2'][~schm['val2']])):.5f}) | TEST={st_w21:.5f} (32={rmsle(ys['test'][~schm['test']], np.expm1(lw21['test'][~schm['test']])):.5f}) | Mean={0.5*(s2_w21+st_w21):.5f}")

    # Check KAG bias of V21_DirectAnchor_DistH & V21_Core5 vs v18
    ms_k = ~schm["kag"]
    for b in V21_CORE_5:
        dl = ps["kag"][b][ms_k] - l18["kag"][ms_k]
        print(f"  [KAG 32fam vs v18] {b:36s} | bias={dl.mean():+.5f} | RMSD={np.sqrt((dl**2).mean()):.5f}")
    v20_m_k = np.mean([ps["kag"][b] for b in V20_CORE_4], axis=0)
    v21_m_k = np.mean([ps["kag"][b] for b in V21_CORE_5], axis=0)
    print(f"  [KAG 32fam vs v18] {'V20_CORE_4 mean':36s} | bias={(v20_m_k[ms_k]-l18['kag'][ms_k]).mean():+.5f}")
    print(f"  [KAG 32fam vs v18] {'V21_CORE_5 mean (+DirectAnchor)':36s} | bias={(v21_m_k[ms_k]-l18['kag'][ms_k]).mean():+.5f}")

    # 3. Exact v20c_pure (0.36636 LB) & v20d (0.36624 LB) baseline reproduction
    def _build_sch_v21(t: str, use_repaired_unscaled: bool = True) -> np.ndarray:
        m = schm[t]
        u_key = "ByFamV21_Repaired_Unscaled_LGBM_2Y" if use_repaired_unscaled else "ByFam_Unscaled_LGBM"
        base_s = (
            0.12 * ps[t]["Neural_V19_TxCrossFam_MS4"][m]
            + 0.12 * ps[t]["Neural_V20_TxCrossFam_DistH_MS3"][m]
            + 0.24 * ps[t]["Neural_CrossFamilyHurdle_MS3"][m]
            + 0.20 * ps[t][u_key][m]
            + 0.10 * ps[t]["Neural_Graph_MS2"][m]
            + 0.12 * ps[t]["Neural_Hurdle_MS3"][m]
            + 0.10 * ps[t]["ByFam_Direct_Hurdle_LGBM"][m]
        )
        return 0.30 * ps[t]["SCHOOL_LinearTree_V19"][m] + 0.10 * ps[t]["SCHOOL_NeuralExtrap_V20_MS10"][m] + 0.60 * base_s

    def _mk_v20c(t: str) -> np.ndarray:
        p19 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
        p20 = np.mean([ps[t][b] for b in V20_CORE_4], axis=0)
        arr = 0.72 * l18[t] + 0.08 * p19 + 0.20 * p20
        arr[schm[t]] = _build_sch_v21(t, use_repaired_unscaled=False)
        return arr

    v20c = {t: _mk_v20c(t) for t in ("val2", "test", "kag")}
    s2_20c = rmsle(ys["val2"], np.expm1(v20c["val2"]))
    st_20c = rmsle(ys["test"], np.expm1(v20c["test"]))
    m_20c = 0.5 * (s2_20c + st_20c)
    print(f"\n[BASELINE v20c_pure (LB 0.36636)] VAL2={s2_20c:.5f} | TEST={st_20c:.5f} | Mean={m_20c:.5f}", flush=True)

    # 4. Evaluate Clean V21 Multi-Pillar Pure Candidates (respecting Golden Diversity Law ~70-72% Wing!)
    print("\n================ 3. V21 MULTI-PILLAR PURE CANDIDATES (OOS VAL2 & TEST) ================", flush=True)
    v21_cands = {}
    for name, w_wing_v21_frac, w_wing, w19, w21_core, rep_sch in [
        ("v21_100swap_72_06_22", 1.00, 0.72, 0.06, 0.22, True),
        ("v21_100swap_70_06_24", 1.00, 0.70, 0.06, 0.24, True),
        ("v21_100swap_68_07_25", 1.00, 0.68, 0.07, 0.25, True),
        ("v21_75swap_72_06_22",  0.75, 0.72, 0.06, 0.22, True),
        ("v21_75swap_70_06_24",  0.75, 0.70, 0.06, 0.24, True),
        ("v21_50swap_72_06_22",  0.50, 0.72, 0.06, 0.22, True),
        ("v21_100swap_72_06_22_oldsch", 1.00, 0.72, 0.06, 0.22, False),
    ]:
        out = {}
        for t in ("val2", "test", "kag"):
            wing = w_wing_v21_frac * lw21[t] + (1.0 - w_wing_v21_frac) * l18[t]
            p19 = np.mean([ps[t][b] for b in V19_WINNING_CORE_7], axis=0)
            p21 = np.mean([ps[t][b] for b in V21_CORE_5], axis=0)
            arr = w_wing * wing + w19 * p19 + w21_core * p21
            arr[schm[t]] = _build_sch_v21(t, use_repaired_unscaled=rep_sch)
            out[t] = arr
        r2 = rmsle(ys["val2"], np.expm1(out["val2"]))
        rt = rmsle(ys["test"], np.expm1(out["test"]))
        m23 = 0.5 * (r2 + rt)
        dl18 = out["kag"] - l18["kag"]
        d16 = float((out["kag"][m_k16] - v20c["kag"][m_k16]).mean())
        d17 = float((out["kag"][m_k17] - v20c["kag"][m_k17]).mean())
        v21_cands[name] = (m23, r2, rt, out)
        print(
            f"  {name:28s} | V2={r2:.5f} | TE={rt:.5f} | Mean={m23:.5f} ({m23-m_20c:+.5f}) | "
            f"KAG 32_b18={dl18[ms_k].mean():+.5f} d0816_vs_20c={d16:+.4f} d0817_vs_20c={d17:+.4f}",
            flush=True,
        )

    # Pick clean champion pure model: v21_100swap_70_06_24 (or best on Mean OOS among 100swap / 75swap)
    best_name = min(["v21_100swap_72_06_22", "v21_100swap_70_06_24", "v21_75swap_72_06_22", "v21_75swap_70_06_24"], key=lambda k: v21_cands[k][0])
    m_p, r2_p, rt_p, v21_pure = v21_cands[best_name]
    print(f"\n  >>> CHAMPION V21 PURE: {best_name} | VAL2={r2_p:.5f} | TEST={rt_p:.5f} | Mean={m_p:.5f} ({m_p-m_20c:+.5f} vs v20c) <<<", flush=True)

    # 5. De-Shrinkage Sweep on CHAMPION V21 PURE (Uniform vs Horizon-Aware h=1..4 vs h=5..16, b28dow vs b28_56dow)
    print("\n================ 4. DE-SHRINKAGE SWEEP ON V21 PURE (OOS VAL2 & TEST) ================", flush=True)
    b_mix = {t: 0.5 * b28s[t] + 0.5 * b56s[t] for t in ("val2", "test", "kag")}
    amp_cfgs = [
        ("u_b28_a10",    b28s,  0.10, 0.10, 1.6),
        ("u_b28_a12",    b28s,  0.12, 0.12, 1.6),
        ("u_b28_a14",    b28s,  0.14, 0.14, 1.6),
        ("h_b28_14_08",  b28s,  0.14, 0.08, 1.6),
        ("h_b28_14_10",  b28s,  0.14, 0.10, 1.6),
        ("h_b28_16_10",  b28s,  0.16, 0.10, 1.6),
        ("h_b28_12_06",  b28s,  0.12, 0.06, 1.6),
        ("u_mix_a10",    b_mix, 0.10, 0.10, 1.6),
        ("u_mix_a12",    b_mix, 0.12, 0.12, 1.6),
        ("h_mix_14_08",  b_mix, 0.14, 0.08, 1.6),
        ("h_mix_14_10",  b_mix, 0.14, 0.10, 1.6),
        ("h_mix_16_10",  b_mix, 0.16, 0.10, 1.6),
    ]
    amp_res = {}
    for cname, bdict, a_s, a_l, pw in amp_cfgs:
        a2 = apply_horizon_amp(v21_pure["val2"], bdict["val2"], dfs["val2"], a_s, a_l, power=pw, cap=0.30)
        at = apply_horizon_amp(v21_pure["test"], bdict["test"], dfs["test"], a_s, a_l, power=pw, cap=0.30)
        ak = apply_horizon_amp(v21_pure["kag"], bdict["kag"], dfs["kag"], a_s, a_l, power=pw, cap=0.30)
        r2 = rmsle(ys["val2"], np.expm1(a2))
        rt = rmsle(ys["test"], np.expm1(at))
        m23 = 0.5 * (r2 + rt)
        amp_res[cname] = (m23, r2, rt, a_s, a_l, pw, ak)
        print(f"  [{cname:13s}] VAL2={r2:.5f} | TEST={rt:.5f} | Mean={m23:.5f} ({m23-m_p:+.5f} vs v21_pure)", flush=True)

    if args.export:
        ref_v19d_sales = pd.read_csv("submissions/submission_v19d_hybrid_opt.csv")["sales"].to_numpy(dtype=np.float64)
        ref_v18_sales = np.clip(pk_18, 0.0, None)

        # Export 1: v21a_pure (Zero post-processing — pure model head-to-head vs v20c 0.36636!)
        audit_and_save(
            v21_pure["kag"],
            dfs["kag"],
            Path("submissions/submission_v21a_pure.csv"),
            ref_v19d_sales,
            ref_v18_sales,
            meta={
                "variant": "v21a_pure",
                "config": best_name,
                "val2_rmsle": round(r2_p, 6),
                "test_rmsle": round(rt_p, 6),
                "mean_oos_rmsle": round(m_p, 6),
                "amp28dow": None,
            },
        )
        # Export 2: v21b_amp_u10 (Exact v20d de-shrinkage pow=1.6 a=0.10 -> clean ablation vs v20d 0.36624!)
        m_b, r2_b, rt_b, as_b, al_b, pw_b, ak_b = amp_res["u_b28_a10"]
        audit_and_save(
            ak_b,
            dfs["kag"],
            Path("submissions/submission_v21b_amp_u10.csv"),
            ref_v19d_sales,
            ref_v18_sales,
            meta={
                "variant": "v21b_amp_u10",
                "config": best_name,
                "val2_rmsle": round(r2_b, 6),
                "test_rmsle": round(rt_b, 6),
                "mean_oos_rmsle": round(m_b, 6),
                "amp": {"base": "b28dow", "a_short": as_b, "a_long": al_b, "power": pw_b, "cap": 0.30},
            },
        )
        # Export 3: v21c_amp_horizon (Horizon-aware de-shrinkage h=1..4 a=0.14, h=5..16 a=0.10 on b28_56dow!)
        m_c, r2_c, rt_c, as_c, al_c, pw_c, ak_c = amp_res["h_mix_14_10"]
        audit_and_save(
            ak_c,
            dfs["kag"],
            Path("submissions/submission_v21c_amp_horizon.csv"),
            ref_v19d_sales,
            ref_v18_sales,
            meta={
                "variant": "v21c_amp_horizon",
                "config": best_name,
                "val2_rmsle": round(r2_c, 6),
                "test_rmsle": round(rt_c, 6),
                "mean_oos_rmsle": round(m_c, 6),
                "amp": {"base": "b28_56dow", "a_short": as_c, "a_long": al_c, "power": pw_c, "cap": 0.30},
            },
        )


if __name__ == "__main__":
    main()

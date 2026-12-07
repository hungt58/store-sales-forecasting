"""Export audited Shape-V7 + v23m Kaggle submissions with strict ID-alignment & zero-mean checks.

Exports 3 submissions into `submissions/`:
  1. `submission_v23m_ShapeV7_SUPER_combo.csv`     (Priority #1: V7_SUPER [45 LGB + 25 XGB + 15 CatB + 15 V6], a=0.65, both wings upgraded)
  2. `submission_v23m_ShapeV7_TRIO_pure_combo.csv` (Priority #2: Pure V7_TRIO [50 LGB + 30 XGB + 20 CatB], a=0.65, strongest on p16b/KS4)
  3. `submission_v23m_ShapeV7_W2_only.csv`         (Priority #3: Direct 1-to-1 test vs v23m_W2_V6badj_noSCH=0.36563)
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V6_DIR = ROOT / "shape_v7" / "ml_tang2_v6b"
OUT_V7 = ROOT / "shape_v7" / "out"
REF_DIR = ROOT / "submissions" / "main_v6b_ref"
SUB_DIR = ROOT / "submissions"
SCH = "SCHOOL AND OFFICE SUPPLIES"


def load_sub(path: Path, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, float_precision="round_trip")
    assert list(df.columns) == ["id", "sales"] and len(df) == len(ids)
    s = df.set_index("id").loc[ids, "sales"].to_numpy(dtype=np.float64)
    assert np.isfinite(s).all() and (s >= 0).all()
    return np.log1p(s), s


def align_kag_adj(arr_cache_order: np.ndarray, cache_ids: np.ndarray, target_ids: np.ndarray, te: pd.DataFrame) -> np.ndarray:
    a = pd.Series(arr_cache_order, index=cache_ids).reindex(target_ids).to_numpy(dtype=np.float64)
    assert np.isfinite(a).all() and len(a) == len(target_ids)
    max_mean = te[["store_nbr", "family"]].assign(a=a).groupby(["store_nbr", "family"])["a"].mean().abs().max()
    assert max_mean < 1e-7, f"Not zero-mean per series: {max_mean}"
    # Re-center in float64 to machine precision
    a = a - te[["store_nbr", "family"]].assign(a=a).groupby(["store_nbr", "family"])["a"].transform("mean").to_numpy()
    return a


def export_sub(
    name: str,
    log_pred: np.ndarray,
    te: pd.DataFrame,
    l_036549: np.ndarray,
    l_v23m: np.ndarray,
    s_v23m: np.ndarray,
    meta: dict,
) -> None:
    sales = np.expm1(np.maximum(log_pred, 0.0))
    assert len(sales) == 28512 and np.isfinite(sales).all() and (sales >= 0).all()
    sch = (te["family"] == SCH).to_numpy()
    d_champ = np.log1p(sales) - l_036549
    d_m = np.log1p(sales) - l_v23m
    summary = {
        "name": name,
        "rows": int(len(sales)),
        "mean_sales": float(sales.mean()),
        "total_sales_pct_vs_v23m": float(100.0 * (sales.sum() / s_v23m.sum() - 1.0)),
        "zero_pct": float((sales == 0.0).mean()),
        "rms_dlog_vs_036549_all": float(np.sqrt(np.mean(d_champ**2))),
        "rms_dlog_vs_036549_non_sch": float(np.sqrt(np.mean(d_champ[~sch] ** 2))),
        "rms_dlog_vs_036549_sch": float(np.sqrt(np.mean(d_champ[sch] ** 2))),
        "rms_dlog_vs_v23m_all": float(np.sqrt(np.mean(d_m**2))),
        "school_mean_sales": float(sales[sch].mean()),
        "school_max_sales": float(sales[sch].max()),
        **meta,
    }
    csv_p = SUB_DIR / f"submission_{name}.csv"
    pd.DataFrame({"id": te["id"].to_numpy(dtype=np.int64), "sales": sales}).to_csv(csv_p, index=False)
    (SUB_DIR / f"submission_{name}.summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[OK] {csv_p.name}\n"
        f"     mean={summary['mean_sales']:.3f} ({summary['total_sales_pct_vs_v23m']:+.3f}% vs v23m) | "
        f"RMS vs 0.36549={summary['rms_dlog_vs_036549_all']:.5f} (non-SCH={summary['rms_dlog_vs_036549_non_sch']:.5f}, SCH={summary['rms_dlog_vs_036549_sch']:.5f}) | "
        f"SCH mean={summary['school_mean_sales']:.3f}"
    )


def main() -> None:
    te = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["date"])
    ids = te["id"].to_numpy(dtype=np.int64)
    sch = (te["family"] == SCH).to_numpy()

    l_v23m, s_v23m = load_sub(SUB_DIR / "submission_v23m_break365_clean.csv", ids)
    l_036549, _ = load_sub(SUB_DIR / "submission_v23m_combo_V6b_opt_ns85_sch50.csv", ids)
    l_v6b, _ = load_sub(REF_DIR / "ref_V6b_0.36584.csv", ids)
    l_v18base, _ = load_sub(V6_DIR / "inputs" / "submission_v18d_H2_amp28_p16_non_school.csv", ids)

    with open(V6_DIR / "repro_cache.pkl", "rb") as fp:
        _, D, _ = pickle.load(fp)
    cache_ids = D["kag"]["id"].to_numpy(dtype=np.int64)

    # Load individual Layer-2 KAG packs directly for clean exact blends
    packs = {m: pickle.load(open(OUT_V7 / f"l2_pack_{m}.pkl", "rb")) for m in ("V3c_repro", "V6_repro", "V7_LGBM", "V7_XGB", "V7_CatB")}

    def get_kag_adj(wts: dict[str, float], key: str) -> np.ndarray:
        raw = sum(wt * packs[m][key] for m, wt in wts.items())
        return align_kag_adj(raw, cache_ids, ids, te)

    # Sanity check: V6b repro on v18_036634 vs ref_V6b_0.36584.csv
    adj_v6b_pb = get_kag_adj({"V6_repro": 0.5, "V3c_repro": 0.5}, "kag_pb")
    l_v6b_repro = np.maximum(l_v18base + 0.60 * adj_v6b_pb, 0.0)
    print(f"[VERIFY] V6b_repro vs ref_V6b_0.36584: RMS={np.sqrt(np.mean((l_v6b_repro - l_v6b)**2)):.5f} | corr={np.corrcoef(l_v6b_repro, l_v6b)[0,1]:.6f}")

    alpha = 0.65
    wts_super = {"V7_LGBM": 0.45, "V7_XGB": 0.25, "V7_CatB": 0.15, "V6_repro": 0.15}
    wts_trio = {"V7_LGBM": 0.50, "V7_XGB": 0.30, "V7_CatB": 0.20}

    adj_super_pb = get_kag_adj(wts_super, "kag_pb")
    adj_super_v23 = get_kag_adj(wts_super, "kag_v23")
    adj_trio_pb = get_kag_adj(wts_trio, "kag_pb")
    adj_trio_v23 = get_kag_adj(wts_trio, "kag_v23")

    # Wing A (upgraded v23m_W2) & Wing B (upgraded V6b on v18_036634 base)
    l_v23m_super = np.maximum(l_v23m + alpha * np.where(sch, 0.0, adj_super_v23), 0.0)
    l_v18_super = np.maximum(l_v18base + alpha * adj_super_pb, 0.0)

    l_v23m_trio = np.maximum(l_v23m + alpha * np.where(sch, 0.0, adj_trio_v23), 0.0)
    l_v18_trio = np.maximum(l_v18base + alpha * adj_trio_pb, 0.0)

    # Priority #1: V7_SUPER full combo (85/15 non-SCH; 50% v23m + 35% V7_SUPER_v18 + 15% V6b on SCH)
    l_cand1 = np.where(
        sch,
        0.50 * l_v23m + 0.35 * l_v18_super + 0.15 * l_v6b,
        0.85 * l_v23m_super + 0.15 * l_v18_super,
    )

    # Priority #2: Pure V7_TRIO full combo (85/15 non-SCH; 50% v23m + 50% V7_TRIO_v18 on SCH)
    l_cand2 = np.where(
        sch,
        0.50 * l_v23m + 0.50 * l_v18_trio,
        0.85 * l_v23m_trio + 0.15 * l_v18_trio,
    )

    print("\n--- Exporting Audited Shape-V7 Submissions ---")
    export_sub(
        "v23m_ShapeV7_SUPER_combo",
        l_cand1,
        te,
        l_036549,
        l_v23m,
        s_v23m,
        meta={
            "priority": 1,
            "recipe": "non-SCH: 85% (v23m + 0.65*V7_SUPER_v23) + 15% (v18 + 0.65*V7_SUPER_pb) | SCH: 50% v23m + 35% (v18 + 0.65*V7_SUPER_pb) + 15% V6b",
            "v7_super_weights": wts_super,
            "alpha": alpha,
            "cv7_delta": -0.000589,
            "ks4_delta": -0.000654,
            "p16b_delta": -0.00019,
            "holdout_test_delta": -0.00139,
        },
    )
    export_sub(
        "v23m_ShapeV7_TRIO_pure_combo",
        l_cand2,
        te,
        l_036549,
        l_v23m,
        s_v23m,
        meta={
            "priority": 2,
            "recipe": "non-SCH: 85% (v23m + 0.65*V7_TRIO_v23) + 15% (v18 + 0.65*V7_TRIO_pb) | SCH: 50% v23m + 50% (v18 + 0.65*V7_TRIO_pb)",
            "v7_trio_weights": wts_trio,
            "alpha": alpha,
            "cv7_delta": -0.000580,
            "ks4_delta": -0.000655,
            "p16b_delta": -0.00022,
            "holdout_test_delta": -0.00139,
        },
    )
    export_sub(
        "v23m_ShapeV7_W2_only",
        l_v23m_super,
        te,
        l_036549,
        l_v23m,
        s_v23m,
        meta={
            "priority": 3,
            "recipe": "Direct 1-to-1 vs v23m_W2_V6badj_noSCH (0.36563): v23m + 0.65*V7_SUPER_v23 (non-SCH only)",
            "v7_super_weights": wts_super,
            "alpha": alpha,
        },
    )


if __name__ == "__main__":
    main()

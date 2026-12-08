"""Export audited Shape-V8 Kaggle submissions (ready for next quota reset).

Exports 3 strictly verified CSVs into `submissions/`:
  1. `submission_v23m_ShapeV8_GRAND_combo.csv`
     Priority #1: Full 4-arch Layer-2 (`35% V8f_LGBM + 20% V8f_XGB + 15% V8f_NN PyTorch + 15% V7_CatB + 15% V6b`, a=0.70)
     Best overall OOS: CV7 = -0.000685 (7/7), KS4 = -0.000759, v23m [V1:-0.00031 V2:-0.00042 TE:-0.00146].
  2. `submission_v23m_ShapeV8_TRIO_pure_combo.csv`
     Priority #2: Pure V8 Trio (`50% V8f_LGBM + 30% V8f_XGB + 20% V8f_NN PyTorch`, a=0.70)
     Strongest KS4 = -0.000760, Holdout TE = -0.00181, v23m TE = -0.00152, maximally orthogonal to 0.36545.
  3. `submission_v23m_036545_plus_ShapeV8_TRIO_50_50.csv`
     Priority #3: 50/50 log-blend of LB-verified 0.36545 champion + Pure V8 Trio combo (safest variance-reduction lock).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V6_DIR = ROOT / "shape_v7" / "ml_tang2_v6b"
V7_OUT = ROOT / "shape_v7" / "out"
V8_OUT = ROOT / "shape_v8" / "out"
SUB_DIR = ROOT / "submissions"
SCH = "SCHOOL AND OFFICE SUPPLIES"


def load_sub(path: Path, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, float_precision="round_trip")
    assert list(df.columns) == ["id", "sales"] and len(df) == len(ids)
    s = df.set_index("id").loc[ids, "sales"].to_numpy(dtype=np.float64)
    assert np.isfinite(s).all() and (s >= 0).all()
    return np.log1p(s), s


def align_kag_adj(arr_cache: np.ndarray, cache_ids: np.ndarray, target_ids: np.ndarray, te: pd.DataFrame) -> np.ndarray:
    a = pd.Series(arr_cache, index=cache_ids).reindex(target_ids).to_numpy(dtype=np.float64)
    assert np.isfinite(a).all() and len(a) == len(target_ids)
    max_mean = te[["store_nbr", "family"]].assign(a=a).groupby(["store_nbr", "family"])["a"].mean().abs().max()
    assert max_mean < 1e-7, f"Not zero-mean per series: {max_mean}"
    return a - te[["store_nbr", "family"]].assign(a=a).groupby(["store_nbr", "family"])["a"].transform("mean").to_numpy()


def export_sub(name: str, log_pred: np.ndarray, te: pd.DataFrame, l_036545: np.ndarray, l_v23m: np.ndarray, s_v23m: np.ndarray, meta: dict) -> None:
    sales = np.expm1(np.maximum(log_pred, 0.0))
    assert len(sales) == 28512 and np.isfinite(sales).all() and (sales >= 0).all()
    sch = (te["family"] == SCH).to_numpy()
    d_45 = np.log1p(sales) - l_036545
    d_m = np.log1p(sales) - l_v23m
    summary = {
        "name": name,
        "rows": int(len(sales)),
        "mean_sales": float(sales.mean()),
        "total_sales_pct_vs_v23m": float(100.0 * (sales.sum() / s_v23m.sum() - 1.0)),
        "zero_pct": float((sales == 0.0).mean()),
        "rms_dlog_vs_036545_all": float(np.sqrt(np.mean(d_45**2))),
        "rms_dlog_vs_036545_non_sch": float(np.sqrt(np.mean(d_45[~sch] ** 2))),
        "rms_dlog_vs_036545_sch": float(np.sqrt(np.mean(d_45[sch] ** 2))),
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
        f"RMS vs 0.36545={summary['rms_dlog_vs_036545_all']:.5f} (non-SCH={summary['rms_dlog_vs_036545_non_sch']:.5f}, SCH={summary['rms_dlog_vs_036545_sch']:.5f}) | "
        f"SCH mean={summary['school_mean_sales']:.3f}"
    )


def main() -> None:
    te = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["date"])
    ids = te["id"].to_numpy(dtype=np.int64)
    sch = (te["family"] == SCH).to_numpy()

    l_v23m, s_v23m = load_sub(SUB_DIR / "submission_v23m_break365_clean.csv", ids)
    l_036545, _ = load_sub(SUB_DIR / "submission_v23m_V6b_plus_ShapeV7_TRIO_50_50.csv", ids)
    l_v18base, _ = load_sub(V6_DIR / "inputs" / "submission_v18d_H2_amp28_p16_non_school.csv", ids)

    with open(V6_DIR / "repro_cache.pkl", "rb") as fp:
        _, D, _ = pickle.load(fp)
    cache_ids = D["kag"]["id"].to_numpy(dtype=np.int64)

    packs = {
        "V8f_LGBM": pickle.load(open(V8_OUT / "l2_pack_V8f_LGBM.pkl", "rb")),
        "V8f_XGB":  pickle.load(open(V8_OUT / "l2_pack_V8f_XGB.pkl", "rb")),
        "V8f_NN":   pickle.load(open(V8_OUT / "l2_pack_V8f_NN.pkl", "rb")),
        "V7_CatB":  pickle.load(open(V7_OUT / "l2_pack_V7_CatB.pkl", "rb")),
        "V6_repro": pickle.load(open(V7_OUT / "l2_pack_V6_repro.pkl", "rb")),
        "V3c_repro":pickle.load(open(V7_OUT / "l2_pack_V3c_repro.pkl", "rb")),
    }

    def get_adj(wts: dict[str, float], key: str) -> np.ndarray:
        raw = sum(wt * packs[m][key] for m, wt in wts.items())
        return align_kag_adj(raw, cache_ids, ids, te)

    alpha = 0.70
    wts_grand = {"V8f_LGBM": 0.35, "V8f_XGB": 0.20, "V8f_NN": 0.15, "V7_CatB": 0.15, "V6_repro": 0.08, "V3c_repro": 0.07}
    wts_trio = {"V8f_LGBM": 0.50, "V8f_XGB": 0.30, "V8f_NN": 0.20}

    adj_g_pb, adj_g_v23 = get_adj(wts_grand, "kag_pb"), get_adj(wts_grand, "kag_v23")
    adj_t_pb, adj_t_v23 = get_adj(wts_trio, "kag_pb"), get_adj(wts_trio, "kag_v23")

    l_v23m_g = np.maximum(l_v23m + alpha * np.where(sch, 0.0, adj_g_v23), 0.0)
    l_v18_g  = np.maximum(l_v18base + alpha * adj_g_pb, 0.0)
    l_grand  = np.where(sch, 0.50 * l_v23m + 0.50 * l_v18_g, 0.85 * l_v23m_g + 0.15 * l_v18_g)

    l_v23m_t = np.maximum(l_v23m + alpha * np.where(sch, 0.0, adj_t_v23), 0.0)
    l_v18_t  = np.maximum(l_v18base + alpha * adj_t_pb, 0.0)
    l_trio   = np.where(sch, 0.50 * l_v23m + 0.50 * l_v18_t, 0.85 * l_v23m_t + 0.15 * l_v18_t)

    l_lock50 = 0.50 * l_036545 + 0.50 * l_trio

    print("--- Exporting Audited Shape-V8 Submissions ---")
    export_sub(
        "v23m_ShapeV8_GRAND_combo",
        l_grand, te, l_036545, l_v23m, s_v23m,
        meta={"priority": 1, "weights": wts_grand, "alpha": alpha, "cv7": -0.000685, "ks4": -0.000759, "holdout_test": -0.00173},
    )
    export_sub(
        "v23m_ShapeV8_TRIO_pure_combo",
        l_trio, te, l_036545, l_v23m, s_v23m,
        meta={"priority": 2, "weights": wts_trio, "alpha": alpha, "cv7": -0.000671, "ks4": -0.000760, "holdout_test": -0.00181},
    )
    export_sub(
        "v23m_036545_plus_ShapeV8_TRIO_50_50",
        l_lock50, te, l_036545, l_v23m, s_v23m,
        meta={"priority": 3, "recipe": "50% LB-verified 0.36545 + 50% ShapeV8_TRIO_pure_combo"},
    )


if __name__ == "__main__":
    main()

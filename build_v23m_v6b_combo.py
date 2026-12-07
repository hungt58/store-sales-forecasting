"""Apply V6b (origin/main) within-series shape adjustment & ensemble to Thịnh's v23m (0.36596 LB).

Verifies exact ID-alignment by reproducing Minh Nhật's W1/W2 (< 1e-7 max log diff) first,
then exports 3 audited Kaggle-ready CSVs into `submissions/`:
  1. `submission_v23m_combo_V6b_E5_sch75.csv`  (Priority #1: 55% v23m_W2 + 45% V6b non-SCH, 75% v23m + 25% V6b SCH)
  2. `submission_v23m_combo_V6b_E4_sch100.csv` (Priority #2: 55% v23m_W2 + 45% V6b non-SCH, 100% v23m SCH)
  3. `submission_v23m_W2_V6badj_noSCH.csv`     (Priority #3: Pure v23m + 0.6 * adj_V6b_v23feat non-SCH)
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

SCH = "SCHOOL AND OFFICE SUPPLIES"
ALPHA = 0.60


def load_sub_aligned(path: Path, target_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, float_precision="round_trip")
    assert list(df.columns) == ["id", "sales"], f"Unexpected columns in {path}: {df.columns}"
    assert len(df) == len(target_ids), f"Row count mismatch in {path}: {len(df)}"
    sales = df.set_index("id").loc[target_ids, "sales"].to_numpy(dtype=np.float64)
    assert np.isfinite(sales).all() and (sales >= 0).all(), f"Invalid values in {path}"
    return np.log1p(sales), sales


def audit_and_export(
    name: str,
    log_pred: np.ndarray,
    te: pd.DataFrame,
    l_v23m: np.ndarray,
    s_v23m: np.ndarray,
    l_v6b: np.ndarray,
    out_dir: Path,
    meta: dict,
) -> Path:
    sales = np.expm1(np.maximum(log_pred, 0.0))
    assert len(sales) == 28512 and np.isfinite(sales).all() and (sales >= 0).all()

    sch = (te["family"] == SCH).to_numpy()
    d_m = np.log1p(sales) - l_v23m
    d_6 = np.log1p(sales) - l_v6b

    summary = {
        "name": name,
        "rows": int(len(sales)),
        "mean_sales": float(sales.mean()),
        "total_sales_pct_vs_v23m": float(100.0 * (sales.sum() / s_v23m.sum() - 1.0)),
        "zero_pct": float((sales == 0.0).mean()),
        "rms_dlog_vs_v23m_all": float(np.sqrt(np.mean(d_m**2))),
        "rms_dlog_vs_v23m_non_sch": float(np.sqrt(np.mean(d_m[~sch] ** 2))),
        "rms_dlog_vs_v23m_sch": float(np.sqrt(np.mean(d_m[sch] ** 2))),
        "rms_dlog_vs_v6b_all": float(np.sqrt(np.mean(d_6**2))),
        "bias_dlog_vs_v23m_all": float(d_m.mean()),
        "school_mean_sales": float(sales[sch].mean()),
        "school_max_sales": float(sales[sch].max()),
        **meta,
    }

    csv_path = out_dir / f"submission_{name}.csv"
    pd.DataFrame({"id": te["id"].to_numpy(dtype=np.int64), "sales": sales}).to_csv(csv_path, index=False)

    json_path = out_dir / f"submission_{name}.summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[OK] {csv_path.name}\n"
        f"     mean={summary['mean_sales']:.3f} ({summary['total_sales_pct_vs_v23m']:+.3f}% vs v23m) | "
        f"zero={100*summary['zero_pct']:.2f}% | "
        f"RMS vs v23m={summary['rms_dlog_vs_v23m_all']:.5f} (non-SCH={summary['rms_dlog_vs_v23m_non_sch']:.5f}, SCH={summary['rms_dlog_vs_v23m_sch']:.5f}) | "
        f"RMS vs V6b={summary['rms_dlog_vs_v6b_all']:.5f} | "
        f"SCH mean={summary['school_mean_sales']:.3f}"
    )
    return csv_path


def main() -> None:
    root = Path(".")
    ref_dir = root / "submissions" / "main_v6b_ref"
    out_dir = root / "submissions"

    te = pd.read_csv(root / "data" / "test.csv", parse_dates=["date"])
    v23m_ids = pd.read_csv(out_dir / "submission_v23m_break365_clean.csv", usecols=["id"])["id"].to_numpy(dtype=np.int64)
    assert np.array_equal(v23m_ids, te["id"].to_numpy(dtype=np.int64)), "v23m and test.csv id order differ!"

    ids = te["id"].to_numpy(dtype=np.int64)
    sch = (te["family"] == SCH).to_numpy()

    # Load reference submissions
    l_v23b, _ = load_sub_aligned(out_dir / "submission_v23b_routed_nohub.csv", ids)
    l_v23m, s_v23m = load_sub_aligned(out_dir / "submission_v23m_break365_clean.csv", ids)
    l_v24e, _ = load_sub_aligned(out_dir / "submission_v24e_v23m_plus_hf21.csv", ids)
    l_v6b, _ = load_sub_aligned(ref_dir / "ref_V6b_0.36584.csv", ids)
    l_w1_ref, _ = load_sub_aligned(ref_dir / "submission_combo_W1_v23b_V6badj_oldfeat_a060_noSCH.csv", ids)
    l_w2_ref, _ = load_sub_aligned(ref_dir / "submission_combo_W2_v23b_V6badj_v23feat_a060_noSCH.csv", ids)

    # Load exact cache_ids from repro_cache.pkl to align adj_V6b_*.npy strictly by id
    with open(ref_dir / "repro_cache.pkl", "rb") as fp:
        _, D, _ = pickle.load(fp)
    cache_ids = D["kag"]["id"].to_numpy(dtype=np.int64)

    adj_old_raw = np.load(ref_dir / "adj_V6b_oldfeat.npy")
    adj_v23_raw = np.load(ref_dir / "adj_V6b_v23feat.npy")

    adj_old = pd.Series(adj_old_raw, index=cache_ids).reindex(ids).to_numpy(dtype=np.float64)
    adj_v23 = pd.Series(adj_v23_raw, index=cache_ids).reindex(ids).to_numpy(dtype=np.float64)
    assert np.isfinite(adj_old).all() and np.isfinite(adj_v23).all()

    # Safety Verification #1: exact reproduction of origin/main W1 and W2
    w1_check = np.maximum(l_v23b + ALPHA * np.where(sch, 0.0, adj_old), 0.0)
    w2_check = np.maximum(l_v23b + ALPHA * np.where(sch, 0.0, adj_v23), 0.0)
    err_w1 = float(np.abs(w1_check - l_w1_ref).max())
    err_w2 = float(np.abs(w2_check - l_w2_ref).max())
    assert err_w1 < 1e-6 and err_w2 < 1e-6, f"Alignment verification failed: err_w1={err_w1}, err_w2={err_w2}"

    # Safety Verification #2: exact within-series zero-mean property
    ser_mean = te[["store_nbr", "family"]].assign(a=adj_v23).groupby(["store_nbr", "family"])["a"].mean().abs().max()
    assert ser_mean < 1e-12, f"adj_v23 is not zero-mean per series: max={ser_mean}"
    print(f"[VERIFY] Exact W1 err={err_w1:.2e}, W2 err={err_w2:.2e}, max|series_mean(adj_v23)|={ser_mean:.2e}")

    # Step 1: Apply V6b within-series shape adjustment (v23feat, alpha=0.60, noSCH) onto v23m & v24e
    l_v23m_w2 = np.maximum(l_v23m + ALPHA * np.where(sch, 0.0, adj_v23), 0.0)
    l_v24e_w2 = np.maximum(l_v24e + ALPHA * np.where(sch, 0.0, adj_v23), 0.0)

    # Step 2: Grand combos combining v23m_W2 / v24e_W2 + V6b (0.36584 LB) in log1p space
    # Optimal quadratic split from verified LB (V6b=0.36584, W2=0.36563, E4=0.36566, E5=0.36557):
    #   non-SCHOOL: 85% v23m_W2 + 15% V6b
    #   SCHOOL:     50% v23m    + 50% V6b
    l_v23m_opt = np.where(
        sch,
        0.50 * l_v23m + 0.50 * l_v6b,
        0.85 * l_v23m_w2 + 0.15 * l_v6b,
    )
    l_v24e_opt = np.where(
        sch,
        0.50 * l_v24e + 0.50 * l_v6b,
        0.85 * l_v24e_w2 + 0.15 * l_v6b,
    )

    # Previous E5/E4 combos kept for reproducibility
    l_e5_sch75 = np.where(
        sch,
        0.75 * l_v23m + 0.25 * l_v6b,
        0.55 * l_v23m_w2 + 0.45 * l_v6b,
    )
    l_e4_sch100 = np.where(
        sch,
        l_v23m,
        0.55 * l_v23m_w2 + 0.45 * l_v6b,
    )

    print("\n--- Exporting Audited Submissions ---")
    audit_and_export(
        "v23m_combo_V6b_opt_ns85_sch50",
        l_v23m_opt,
        te,
        l_v23m,
        s_v23m,
        l_v6b,
        out_dir,
        meta={
            "priority": 1,
            "recipe": "non-SCH: 85% (v23m + 0.6*adj_V6b_v23feat) + 15% V6b | SCH: 50% v23m + 50% V6b",
            "base_thinh": "submission_v23m_break365_clean.csv (0.36596 LB)",
            "base_main": "ref_V6b_0.36584.csv (0.36584 LB)",
            "alpha": ALPHA,
            "expected_lb": "~0.36548-0.36549",
        },
    )
    audit_and_export(
        "v24e_combo_V6b_opt_ns85_sch50",
        l_v24e_opt,
        te,
        l_v23m,
        s_v23m,
        l_v6b,
        out_dir,
        meta={
            "priority": 2,
            "recipe": "non-SCH: 85% (v24e + 0.6*adj_V6b_v23feat) + 15% V6b | SCH: 50% v24e + 50% V6b",
            "base_thinh": "submission_v24e_v23m_plus_hf21.csv (v23m + 10% HF21, Mean OOS 0.37600)",
            "base_main": "ref_V6b_0.36584.csv (0.36584 LB)",
            "alpha": ALPHA,
        },
    )
    audit_and_export(
        "v23m_combo_V6b_E5_sch75",
        l_e5_sch75,
        te,
        l_v23m,
        s_v23m,
        l_v6b,
        out_dir,
        meta={
            "priority": 1,
            "recipe": "non-SCH: 55% (v23m + 0.6*adj_V6b_v23feat) + 45% V6b | SCH: 75% v23m + 25% V6b",
            "base_thinh": "submission_v23m_break365_clean.csv (0.36596 LB)",
            "base_main": "ref_V6b_0.36584.csv (0.36584 LB)",
            "alpha": ALPHA,
        },
    )
    audit_and_export(
        "v23m_combo_V6b_E4_sch100",
        l_e4_sch100,
        te,
        l_v23m,
        s_v23m,
        l_v6b,
        out_dir,
        meta={
            "priority": 2,
            "recipe": "non-SCH: 55% (v23m + 0.6*adj_V6b_v23feat) + 45% V6b | SCH: 100% v23m",
            "base_thinh": "submission_v23m_break365_clean.csv (0.36596 LB)",
            "base_main": "ref_V6b_0.36584.csv (0.36584 LB)",
            "alpha": ALPHA,
        },
    )
    audit_and_export(
        "v23m_W2_V6badj_noSCH",
        l_v23m_w2,
        te,
        l_v23m,
        s_v23m,
        l_v6b,
        out_dir,
        meta={
            "priority": 3,
            "recipe": "Pure v23m + 0.6*adj_V6b_v23feat (non-SCH only, SCH untouched)",
            "base_thinh": "submission_v23m_break365_clean.csv (0.36596 LB)",
            "alpha": ALPHA,
        },
    )


if __name__ == "__main__":
    main()

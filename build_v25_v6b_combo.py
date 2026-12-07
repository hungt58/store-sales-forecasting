"""Sprint V25 Grand Combo — Orthogonal Chronos-2 Foundation Upgrade on `0.36549` (`v23m + V6b`).

Decomposes every 16-day forecast orthogonally in log1p space:
  f(s, t) = Series_Level(s) + Within_Series_Shape(s, t)
- `V6b` (`adj_V6b_v23feat`, zero-mean per series) owns Within-Series Shape (`0.36596 -> 0.36549` LB).
- `Chronos-2` (`0.5 * Cov_Full + 0.5 * StoreCross_Full`, 32 non-SCHOOL families only) contributes
  orthogonal pretrained Series-Level signal (`<delta_level, adj_V6b> == 0` identically!), while
  leaving `SCHOOL` (`50% v23m + 50% V6b`), closed/zero series, and glitch-day shape 100% intact.

Exports 3 audited Kaggle-ready CSVs (+ `.summary.json`) into `submissions/`:
  1. `submission_v25a_combo_V6b_c2level_zb18.csv` (Priority #1: Pure Series-Level, 0 global bias, w=0.18)
  2. `submission_v25b_combo_V6b_c2level_raw14.csv` (Priority #2: Pure Series-Level, raw macro level, w=0.14)
  3. `submission_v25c_combo_V6b_c2full_raw08.csv`  (Priority #3: Active-gated full Chronos-2 blend, w=0.08)
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

SCH = "SCHOOL AND OFFICE SUPPLIES"
CHRONOS_PILLARS = ("V25_Chronos2_Cov_Full", "V25_Chronos2_StoreCross_Full")
CUTOFF_RANGES = {
    "val1": ("2017-06-29", "2017-07-14"),
    "val2": ("2017-07-15", "2017-07-30"),
    "test": ("2017-07-31", "2017-08-15"),
}


def rmsle_log(y_log: np.ndarray, p_log: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_log - p_log) ** 2)))


def load_sub_aligned(path: Path, target_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, float_precision="round_trip")
    assert list(df.columns) == ["id", "sales"], f"Unexpected columns in {path}: {df.columns}"
    assert len(df) == len(target_ids), f"Row count mismatch in {path}: {len(df)}"
    sales = df.set_index("id").loc[target_ids, "sales"].to_numpy(dtype=np.float64)
    assert np.isfinite(sales).all() and (sales >= 0.0).all(), f"Invalid values in {path}"
    return np.log1p(sales), sales


def load_chronos2_aligned(v25_dir: Path, tag: str, ids: np.ndarray, p_open: np.ndarray) -> np.ndarray:
    arrs = []
    for pillar in CHRONOS_PILLARS:
        z = np.load(v25_dir / f"{tag}_{pillar}.npz")
        s = pd.Series(z["pred"].astype(np.float64), index=z["id"].astype(np.int64))
        vals = s.loc[ids].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all(), f"Non-finite values in {tag}_{pillar}"
        arrs.append(np.clip(vals, 0.0, 14.0) * p_open)
    return 0.5 * arrs[0] + 0.5 * arrs[1]


def apply_c2_variant(
    base_log: np.ndarray,
    c2_log: np.ndarray,
    df: pd.DataFrame,
    p_open: np.ndarray,
    mode: str,
    weight: float,
) -> np.ndarray:
    """Apply clean Chronos-2 upgrade on 32 non-SCHOOL families only; SCHOOL untouched."""
    out = base_log.copy()
    m = (df["family"] != SCH).to_numpy()
    b = base_log[m]
    c = c2_log[m]

    if mode in ("level_zb", "level_raw"):
        sub_keys = df.loc[m, ["store_nbr", "family"]].reset_index(drop=True)
        g = [sub_keys["store_nbr"], sub_keys["family"]]
        ser_d = pd.Series(c - b).groupby(g).transform("mean").to_numpy(dtype=np.float64)
        ser_b = pd.Series(b).groupby(g).transform("mean").to_numpy(dtype=np.float64)
        # Protect strictly-zero / near-zero inactive series
        active = (b > 1e-6) & (ser_b > 0.05)
        if mode == "level_zb":
            ser_d = np.where(active, ser_d - ser_d[active].mean(), 0.0)
        else:
            ser_d = np.where(active, ser_d, 0.0)
        out[m] = np.clip(b + weight * ser_d, 0.0, 18.0) * p_open[m]
    elif mode == "full_raw_gated":
        gate = np.clip(b / 0.5, 0.0, 1.0)
        out[m] = np.clip(b + (weight * gate) * (c - b), 0.0, 18.0) * p_open[m]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return out


def verify_oos(root: Path, v25_dir: Path) -> dict[str, dict[str, float]]:
    """Run exact leak-free OOS audit on VAL1, VAL2, TEST over the 0.36549 (v23m + V6b) base."""
    tr = pd.read_csv(root / "data" / "train.csv", usecols=["id", "date", "store_nbr", "family", "sales"])
    tr["date"] = pd.to_datetime(tr["date"])
    tr["y_log"] = np.log1p(tr["sales"].to_numpy(dtype=np.float64))

    fr = pickle.load(open(root / "shape_v7" / "ml_tang2_v6b" / "pp" / "ml" / "frames_ml.pkl", "rb"))["frames"]
    l2_v6 = pickle.load(open(root / "shape_v7" / "out" / "l2_pack_V6_repro.pkl", "rb"))

    D = {}
    for t, (d1, d2) in CUTOFF_RANGES.items():
        f = fr[t][0].reset_index(drop=True)
        fu = tr[(tr["date"] >= d1) & (tr["date"] <= d2)][["id", "date", "store_nbr", "family", "y_log"]].reset_index(drop=True)
        fu["p_open"] = np.clip(np.load(root / "submissions" / "cache_v9" / f"{t}_p_open.npy"), 0.0, 1.0)
        m = f[["date", "store_nbr", "family"]].merge(fu, on=["date", "store_nbr", "family"], how="left")
        assert m["y_log"].notna().all(), f"Alignment error on {t}"

        ids = m["id"].to_numpy(dtype=np.int64)
        y_log = m["y_log"].to_numpy(dtype=np.float64)
        p_open = m["p_open"].to_numpy(dtype=np.float64)
        sch = (f["family"] == SCH).to_numpy()

        v23m = np.load(root / "shape_v7" / "v23m_aligned" / f"v23m_{t}.npy")
        oof_v6 = pd.read_csv(root / "shape_v7" / "ml_tang2_v6b" / f"oof_{t}.csv")
        oof_v6["date"] = pd.to_datetime(oof_v6["date"])
        v6_raw = np.log1p(
            np.clip(
                f[["date", "store_nbr", "family"]]
                .merge(oof_v6[["date", "store_nbr", "family", "pred"]], on=["date", "store_nbr", "family"], how="left")["pred"]
                .to_numpy(dtype=np.float64),
                0.0,
                None,
            )
        )
        v23m_w2 = np.maximum(v23m + 0.60 * np.where(sch, 0.0, l2_v6["v23"][t]), 0.0)
        v6_full = np.maximum(v6_raw + np.where(sch, 0.0, l2_v6["pb"][t]), 0.0)
        combo = np.where(sch, 0.50 * v23m + 0.50 * v6_full, 0.85 * v23m_w2 + 0.15 * v6_full)
        c2 = load_chronos2_aligned(v25_dir, t, ids, p_open)
        D[t] = dict(f=f, y=y_log, po=p_open, base=combo, c2=c2)

    r1_0, r2_0, rt_0 = [rmsle_log(D[t]["y"], D[t]["base"]) for t in ("val1", "val2", "test")]
    m0 = 0.5 * (r2_0 + rt_0)
    print(f"[OOS BASE 0.36549] VAL1={r1_0:.5f} | VAL2={r2_0:.5f} | TEST={rt_0:.5f} | Mean(V2,TE)={m0:.5f}")

    specs = {
        "v25a_combo_V6b_c2level_zb18": ("level_zb", 0.18),
        "v25b_combo_V6b_c2level_raw14": ("level_raw", 0.14),
        "v25c_combo_V6b_c2full_raw08": ("full_raw_gated", 0.08),
    }
    oos_metrics = {}
    for name, (mode, w) in specs.items():
        rs = []
        for t in ("val1", "val2", "test"):
            p = apply_c2_variant(D[t]["base"], D[t]["c2"], D[t]["f"], D[t]["po"], mode=mode, weight=w)
            rs.append(rmsle_log(D[t]["y"], p))
        mn = 0.5 * (rs[1] + rs[2])
        oos_metrics[name] = {
            "oos_val1": round(rs[0], 6),
            "oos_val2": round(rs[1], 6),
            "oos_test": round(rs[2], 6),
            "oos_mean23": round(mn, 6),
            "delta_val1_vs_036549": round(rs[0] - r1_0, 6),
            "delta_val2_vs_036549": round(rs[1] - r2_0, 6),
            "delta_test_vs_036549": round(rs[2] - rt_0, 6),
            "delta_mean23_vs_036549": round(mn - m0, 6),
        }
        print(
            f"  {name:32s} | V1={rs[0]:.5f} ({rs[0]-r1_0:+.5f}) | "
            f"V2={rs[1]:.5f} ({rs[1]-r2_0:+.5f}) | TE={rs[2]:.5f} ({rs[2]-rt_0:+.5f}) | "
            f"Mean23={mn:.5f} ({mn-m0:+.5f})"
        )
    return oos_metrics


def audit_and_export(
    name: str,
    log_pred: np.ndarray,
    te: pd.DataFrame,
    l_base: np.ndarray,
    s_base: np.ndarray,
    adj_v23: np.ndarray,
    out_dir: Path,
    meta: dict,
) -> Path:
    sales = np.expm1(np.maximum(log_pred, 0.0))
    assert len(sales) == 28512 and np.isfinite(sales).all() and (sales >= 0.0).all()

    sch = (te["family"] == SCH).to_numpy()
    m16 = (te["date"] == "2017-08-16").to_numpy() & (~sch)
    m17 = (te["date"] == "2017-08-17").to_numpy() & te["store_nbr"].isin([7, 8, 24, 42]).to_numpy() & (~sch)

    d = np.log1p(sales) - l_base
    # Verify SCHOOL is bit-for-bit untouched
    max_sch_diff = float(np.abs(d[sch]).max())
    assert max_sch_diff < 1e-12, f"SCHOOL modified unexpectedly: max_diff={max_sch_diff}"

    # Inner product / correlation between our delta and V6b within-series shape adjustment on non-SCHOOL
    corr_adj = float(np.corrcoef(d[~sch], adj_v23[~sch])[0, 1])

    summary = {
        "name": name,
        "rows": int(len(sales)),
        "mean_sales": float(sales.mean()),
        "total_sales_pct_vs_036549": float(100.0 * (sales.sum() / s_base.sum() - 1.0)),
        "zero_pct": float((sales == 0.0).mean()),
        "rms_dlog_vs_036549_all": float(np.sqrt(np.mean(d**2))),
        "rms_dlog_vs_036549_non_sch": float(np.sqrt(np.mean(d[~sch] ** 2))),
        "max_dlog_vs_036549_sch": max_sch_diff,
        "bias_dlog_vs_036549_non_sch": float(d[~sch].mean()),
        "corr_delta_with_V6b_shape_adj": corr_adj,
        "glitch_0816_dlog_vs_036549": float(d[m16].mean()),
        "glitch_0817_dlog_vs_036549": float(d[m17].mean()),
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
        f"     mean={summary['mean_sales']:.3f} ({summary['total_sales_pct_vs_036549']:+.3f}% vs 0.36549) | "
        f"zero={100*summary['zero_pct']:.2f}% | "
        f"RMS vs 0.36549={summary['rms_dlog_vs_036549_all']:.5f} (bias32f={summary['bias_dlog_vs_036549_non_sch']:+.6f}) | "
        f"corr(delta, V6b_shape)={corr_adj:+.5f} | SCH_diff={max_sch_diff:.1e}"
    )
    return csv_path


def main() -> None:
    root = Path(".")
    out_dir = root / "submissions"
    v25_dir = out_dir / "cache_v25"
    ref_dir = out_dir / "main_v6b_ref"

    print("=== 1. STRICT OOS VERIFICATION (VAL1 / VAL2 / TEST) ===")
    oos_metrics = verify_oos(root, v25_dir)

    te = pd.read_csv(root / "data" / "test.csv", parse_dates=["date"])
    ids = te["id"].to_numpy(dtype=np.int64)

    # Load exact 0.36549 LB champion base
    base_csv = out_dir / "submission_v23m_combo_V6b_opt_ns85_sch50.csv"
    l_base, s_base = load_sub_aligned(base_csv, ids)

    # Load p_open (exact alignment to test.csv ids) & V6b shape adj for orthogonality verification
    p_open_kag = np.clip(np.load(out_dir / "cache_v9" / "kag_p_open.npy"), 0.0, 1.0)
    assert len(p_open_kag) == len(ids)

    with open(ref_dir / "repro_cache.pkl", "rb") as fp:
        _, D_ref, _ = pickle.load(fp)
    cache_ids = D_ref["kag"]["id"].to_numpy(dtype=np.int64)
    adj_v23 = pd.Series(np.load(ref_dir / "adj_V6b_v23feat.npy"), index=cache_ids).reindex(ids).to_numpy(dtype=np.float64)

    # Load Chronos-2 KAG (0.5 * Cov_Full + 0.5 * StoreCross_Full)
    c2_kag = load_chronos2_aligned(v25_dir, "kag", ids, p_open_kag)

    candidates = [
        (
            "v25a_combo_V6b_c2level_zb18",
            "level_zb",
            0.18,
            1,
            "0.36549 (v23m+V6b) + 0.18 * zero-bias per-series 16d level delta from Chronos-2 (Cov_Full+StoreCross, 32f active only; V6b shape & SCHOOL 100% preserved)",
        ),
        (
            "v25b_combo_V6b_c2level_raw14",
            "level_raw",
            0.14,
            2,
            "0.36549 (v23m+V6b) + 0.14 * raw per-series 16d level delta from Chronos-2 (Cov_Full+StoreCross, 32f active only; V6b shape & SCHOOL 100% preserved)",
        ),
        (
            "v25c_combo_V6b_c2full_raw08",
            "full_raw_gated",
            0.08,
            3,
            "0.36549 (v23m+V6b) + 0.08 * active-gated full Chronos-2 (Cov_Full+StoreCross, 32f only; SCHOOL 100% preserved)",
        ),
    ]

    print("\n=== 2. EXPORTING AUDITED KAG SUBMISSIONS ===")
    for name, mode, w, prio, recipe in candidates:
        pred_log = apply_c2_variant(l_base, c2_kag, te, p_open_kag, mode=mode, weight=w)
        audit_and_export(
            name=name,
            log_pred=pred_log,
            te=te,
            l_base=l_base,
            s_base=s_base,
            adj_v23=adj_v23,
            out_dir=out_dir,
            meta={
                "priority": prio,
                "mode": mode,
                "weight": w,
                "base_submission": base_csv.name,
                "chronos_pillars": list(CHRONOS_PILLARS),
                "recipe": recipe,
                **oos_metrics[name],
            },
        )


if __name__ == "__main__":
    main()

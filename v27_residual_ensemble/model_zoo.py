"""Unified Model Zoo Loader & Exact Row-Order Aligner for V9..V27 Cached Models.

Loads and aligns onto the canonical RAW row order matching data/validate_split.csv,
data/test_split.csv, and data/test.csv (28,512 rows per 16-day split):
  - Full-28512 DL & GBDT models from submissions/cache_v9..v27
  - Foundation models (Chronos2 x3, TabPFN2 x2) from submissions/cache_v25/*.npz
  - SCHOOL AND OFFICE SUPPLIES specialist models
  - V6b within-series shape reference (KAG) & V27g Grand Convex backbone
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_WINDOWS = {
    "val1": ("2017-06-29", "2017-07-14"),
    "val2": ("2017-07-15", "2017-07-30"),
    "test": ("2017-07-31", "2017-08-15"),
    "kag": ("2017-08-16", "2017-08-31"),
}

SPLITS = ("val1", "val2", "test", "kag")


@dataclass
class ModelZooData:
    model_names: list[str]
    preds: dict[str, np.ndarray]
    school_names: list[str]
    school_preds: dict[str, np.ndarray]
    shape_refiner: dict[str, np.ndarray]
    p_open: dict[str, np.ndarray]
    targets: dict[str, np.ndarray]
    split_frames: dict[str, pd.DataFrame]
    kag_refs: dict[str, np.ndarray]
    kag_v6b_adj: dict[str, np.ndarray]
    school_mask: np.ndarray
    num_to_raw: np.ndarray
    raw_to_num: np.ndarray


def rmsle(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    d = np.clip(y_pred_log, 0.0, None) - y_true_log
    return float(np.sqrt(np.mean(d * d)))


def _align_auto(arr: np.ndarray, y_ref: np.ndarray, num_to_raw: np.ndarray) -> tuple[np.ndarray, float]:
    a = arr.astype(np.float64).ravel()
    r_raw = rmsle(y_ref, a)
    a_nr = a[num_to_raw]
    r_num = rmsle(y_ref, a_nr)
    if r_num < r_raw:
        return a_nr.astype(np.float32), r_num
    return a.astype(np.float32), r_raw


def load_model_zoo(root: Path) -> ModelZooData:
    data_dir = root / "data"
    sub_dir = root / "submissions"
    ch_cache = root / "clean_hybrid" / "artifacts" / "cache"

    train_df = pd.read_csv(data_dir / "train.csv", parse_dates=["date"])
    test_kag = pd.read_csv(data_dir / "test.csv", parse_dates=["date"])

    split_frames: dict[str, pd.DataFrame] = {}
    targets: dict[str, np.ndarray] = {}
    for s in ("val1", "val2", "test"):
        d0, d1 = SPLIT_WINDOWS[s]
        df = train_df[(train_df["date"] >= d0) & (train_df["date"] <= d1)].reset_index(drop=True)
        assert len(df) == 28512, f"Unexpected rows in {s}: {len(df)}"
        split_frames[s] = df
        targets[s] = np.log1p(np.clip(df["sales"].to_numpy(dtype=np.float64), 0.0, None))
    split_frames["kag"] = test_kag.reset_index(drop=True)

    raw_to_num = test_kag.sort_values(["date", "store_nbr", "family"]).index.to_numpy()
    num_to_raw = np.argsort(raw_to_num)
    school_mask = (test_kag["family"].astype(str).to_numpy() == "SCHOOL AND OFFICE SUPPLIES")

    kag_refs: dict[str, np.ndarray] = {}
    ref_files = {
        "v27g": "submission_v27g_GrandConvex_V6b_V7_V85_v24e_ByFam.csv",
        "v23m": "submission_v23m_break365_clean.csv",
        "v6b_ref": "main_v6b_ref/ref_V6b_0.36584.csv",
    }
    for key, rel in ref_files.items():
        p = sub_dir / rel
        if p.exists():
            s_arr = pd.read_csv(p)["sales"].to_numpy(dtype=np.float64)
            kag_refs[key] = np.log1p(np.clip(s_arr, 0.0, None))
    y_kag_ref = kag_refs["v27g"]

    kag_v6b_adj: dict[str, np.ndarray] = {}
    for adj_name in ("adj_V6b_oldfeat", "adj_V6b_v23feat"):
        p = sub_dir / "main_v6b_ref" / f"{adj_name}.npy"
        if p.exists():
            kag_v6b_adj[adj_name] = np.load(p).astype(np.float32).ravel()

    discovered: dict[str, dict[str, Path]] = defaultdict(dict)
    for d in sorted(sub_dir.glob("cache_v*")):
        if not d.is_dir() or d.name.endswith("_logs"):
            continue
        for f in sorted(d.glob("*.npy")):
            name = f.stem
            for pref in ("val1_", "val2_", "test_", "kag_"):
                if name.startswith(pref):
                    discovered[f"{d.name}/{name[len(pref):]}"][pref[:-1]] = f
                    break
        for f in sorted(d.glob("*.npz")):
            name = f.stem
            for pref in ("val1_", "val2_", "test_", "kag_"):
                if name.startswith(pref):
                    discovered[f"{d.name}/{name[len(pref):]}"][pref[:-1]] = f
                    break

    if ch_cache.exists():
        for f in sorted(ch_cache.glob("*.npy")):
            name = f.stem
            for pref in ("VAL1_", "VAL2_", "TEST_", "KAG_"):
                if name.startswith(pref):
                    discovered[f"clean_hybrid/{name[len(pref):]}"][pref[:-1].lower()] = f
                    break

    model_names: list[str] = []
    per_split_cols: dict[str, list[np.ndarray]] = {s: [] for s in SPLITS}
    school_names: list[str] = []
    per_split_sch: dict[str, list[np.ndarray]] = {s: [] for s in SPLITS}

    stores_sorted = np.sort(test_kag["store_nbr"].unique())
    fams_sorted = np.sort(test_kag["family"].astype(str).unique())
    sch_fam_idx = int(np.where(fams_sorted == "SCHOOL AND OFFICE SUPPLIES")[0][0])

    for key, files in sorted(discovered.items()):
        if len(files) != 4:
            continue
        if any(tok in key for tok in ("p_open", "StoreDayLevel", "ShapeRefiner")):
            continue

        if next(iter(files.values())).suffix == ".npz":
            cols = {}
            ok = True
            for s in SPLITS:
                z = np.load(files[s])
                ids, pred = z["id"], z["pred"].astype(np.float64)
                df_ids = split_frames[s]["id"].to_numpy()
                if len(ids) == len(df_ids) and (ids == df_ids).all():
                    aligned = pred
                else:
                    aligned = pd.Series(pred, index=ids).reindex(df_ids).to_numpy()
                if not np.isfinite(aligned).all():
                    ok = False
                    break
                cols[s] = np.clip(aligned, 0.0, 12.0).astype(np.float32)
            if ok:
                model_names.append(key)
                for s in SPLITS:
                    per_split_cols[s].append(cols[s])
            continue

        raw_arrs = {s: np.load(files[s]) for s in SPLITS}

        if raw_arrs["kag"].shape == (16, 54):
            cols = {}
            for s in SPLITS:
                grid = np.zeros((16, len(stores_sorted), len(fams_sorted)), dtype=np.float32)
                grid[:, :, sch_fam_idx] = np.clip(raw_arrs[s].astype(np.float32), 0.0, 12.0)
                cols[s] = grid.reshape(-1)[num_to_raw]
            school_names.append(key)
            for s in SPLITS:
                per_split_sch[s].append(cols[s])
            continue

        if any(a.size != 28512 for a in raw_arrs.values()):
            continue

        if "SCHOOL" in key:
            cols = {}
            for s in SPLITS:
                y_ref = y_kag_ref if s == "kag" else targets[s]
                a = raw_arrs[s].astype(np.float64).ravel()
                r_raw = rmsle(y_ref[school_mask], a[school_mask])
                a_nr = a[num_to_raw]
                r_num = rmsle(y_ref[school_mask], a_nr[school_mask])
                chosen = a_nr if r_num < r_raw else a
                out = np.zeros(28512, dtype=np.float32)
                out[school_mask] = np.clip(chosen[school_mask], 0.0, 12.0).astype(np.float32)
                cols[s] = out
            school_names.append(key)
            for s in SPLITS:
                per_split_sch[s].append(cols[s])
            continue

        cols = {}
        scores = {}
        ok = True
        for s in SPLITS:
            y_ref = y_kag_ref if s == "kag" else targets[s]
            a_aligned, r = _align_auto(raw_arrs[s], y_ref, num_to_raw)
            if not np.isfinite(a_aligned).all():
                ok = False
                break
            cols[s] = np.clip(a_aligned, 0.0, 12.0)
            scores[s] = r
        if ok and max(scores["val1"], scores["val2"], scores["test"]) < 0.65:
            model_names.append(key)
            for s in SPLITS:
                per_split_cols[s].append(cols[s])

    preds = {s: np.column_stack(per_split_cols[s]).astype(np.float32) for s in SPLITS}
    school_preds = {s: np.column_stack(per_split_sch[s]).astype(np.float32) for s in SPLITS}

    shape_refiner: dict[str, np.ndarray] = {}
    for s in SPLITS:
        p = ch_cache / f"{s.upper()}_ShapeRefiner.npy"
        if p.exists():
            shape_refiner[s] = np.load(p).astype(np.float32).ravel()[num_to_raw]
        else:
            shape_refiner[s] = np.zeros(28512, dtype=np.float32)

    p_open: dict[str, np.ndarray] = {}
    for s in SPLITS:
        p = ch_cache / f"{s.upper()}_p_open.npy"
        if p.exists():
            po = np.load(p).astype(np.float32)
            po_full = np.repeat(po[:, :, None], len(fams_sorted), axis=2).reshape(-1)[num_to_raw]
            p_open[s] = np.clip(po_full, 0.0, 1.0)
        else:
            p_open[s] = np.ones(28512, dtype=np.float32)

    return ModelZooData(
        model_names=model_names,
        preds=preds,
        school_names=school_names,
        school_preds=school_preds,
        shape_refiner=shape_refiner,
        p_open=p_open,
        targets=targets,
        split_frames=split_frames,
        kag_refs=kag_refs,
        kag_v6b_adj=kag_v6b_adj,
        school_mask=school_mask,
        num_to_raw=num_to_raw,
        raw_to_num=raw_to_num,
    )

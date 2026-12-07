"""Sprint v20 Breakthrough Production Pipeline — 100%-CPU Optimized Edition!

Architecture tuned empirically on 8C/16T (25.7 GB RAM, local CPU):
  - Phase 1 (GBDT, BEFORE PyTorch):
      * DirectPanelV20_HorizonSplit_LGBM -> ThreadPoolExecutor(4w x 4t = 16t, ~96-99% CPU, zero X_tr copy)
      * DirectPanelV20_HorizonSplit_XGB  -> ThreadPoolExecutor(2w x 8t = 16t, ~99.9% CPU, zero X_tr copy)
  - Phase 2A (Small Neural MLP — SCHOOL_NeuralExtrap_V20_MS10):
      * Global cross-cutoff ProcessPoolExecutor(16w x 1t, pinned OMP/MKL=1, interop=1) -> 5x-7x faster!
  - Phase 2B (Medium Neural Suite — StoreDecomp_DistH_MS4 + TxCrossFam_DistH_MS3):
      * Global cross-cutoff ProcessPoolExecutor(8w x 2t fp32, pinned OMP/MKL=2, interop=1), longest-first scheduling!
      * Eliminates all per-cutoff barrier stalls & Wave-2 idle slots -> ~96-100% CPU end-to-end!
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

from src.cpu_runtime import CpuMonitor, pin_worker_threads, recommend_cpu_plan
from src.metrics import rmsle
from src.neural_models import NeuralPanelData, align_panel_predictions, build_neural_panel
from src.v19_core import forecast_future_transactions, repair_panel_v19
from src.v20_breakthrough import (
    _DistCountPanelHistoryV20,
    build_flat_v20,
    predict_dp_v20_horizonsplit_lgbm,
    predict_dp_v20_horizonsplit_xgb,
    predict_v20_store_decomp_disth,
    predict_v20_tx_crossfam_disth,
)
from src.v20_models import _train_school_neural_extrap_seed, prepare_school_neural_extrap_tensors
from train_v9 import build_cutoffs

V20_NEURAL_SEEDS = {
    "V20_StoreDecomp_DistH": [2071, 3071, 4071, 5071],
    "V20_TxCrossFam_DistH": [2081, 3081, 4081],
}

V20_NEURAL_NAMES = {
    "V20_StoreDecomp_DistH": "Neural_V20_StoreDecomp_DistH_MS4",
    "V20_TxCrossFam_DistH": "Neural_V20_TxCrossFam_DistH_MS3",
}

V20_GBDT_NAMES = [
    "DirectPanelV20_HorizonSplit_LGBM",
    "DirectPanelV20_HorizonSplit_XGB",
]

SCHOOL_NE_SEEDS_1 = (2051, 2052, 2053, 2054, 2055)
SCHOOL_NE_SEEDS_2 = (2056, 2057, 2058, 2059, 2060)


def _v20_neural_worker(
    tag: str,
    kind: str,
    seed: int,
    npanel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    full_tx: np.ndarray,
    cp: Path,
    threads: int,
) -> tuple[str, str, int, float, float]:
    pin_worker_threads(threads)
    t0 = time.perf_counter()
    if kind == "V20_StoreDecomp_DistH":
        raw = predict_v20_store_decomp_disth(npanel, data_dir, seed=seed, steps=4000, samples=104000, threads=threads, full_tx=full_tx)
    elif kind == "V20_TxCrossFam_DistH":
        raw = predict_v20_tx_crossfam_disth(npanel, data_dir, seed=seed, steps=4000, samples=104000, threads=threads, full_tx=full_tx)
    else:
        raise ValueError(f"Unknown V20 neural kind: {kind}")
    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
    return tag, kind, seed, dt, sc


def _v20_school_seed_worker(tag: str, block_id: int, payload: tuple) -> tuple[str, int, int, np.ndarray]:
    seed = payload[0]
    pred_flat = _train_school_neural_extrap_seed(payload)
    return tag, block_id, seed, pred_flat


def run_v20_cutoff_gbdt(
    spec: dict,
    data_dir: Path,
    c9: Path,
    c19: Path,
    c20: Path,
    force: bool,
) -> None:
    """Phase 1: 100%-CPU ThreadPool GBDTs BEFORE PyTorch ever initializes OpenMP/MKL."""
    tag = spec["tag"]
    tr_df, fu_df = spec["train_df"], spec["future_df"]
    p_open = np.clip(np.load(c9 / f"{tag}_p_open.npy"), 0.0, 1.0)
    c20.mkdir(parents=True, exist_ok=True)
    has_y = "sales" in fu_df.columns
    y_true = fu_df["sales"].to_numpy() if has_y else None
    m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"

    need_lgb = force or not (c20 / f"{tag}_DirectPanelV20_HorizonSplit_LGBM.npy").exists()
    need_xgb = force or not (c20 / f"{tag}_DirectPanelV20_HorizonSplit_XGB.npy").exists()
    if not (need_lgb or need_xgb):
        print(f"  [{tag.upper()} GBDT] already cached!", flush=True)
        return

    print(f"\n==================== V20 PHASE 1 (100%-CPU GBDT) [{tag.upper()}] ====================", flush=True)
    t0 = time.perf_counter()
    npanel_raw, _ = build_neural_panel(tr_df, fu_df, repair_promo=False)
    npanel, recs = repair_panel_v19(npanel_raw, repair_history=True)
    del npanel_raw
    tx_cache = c19 / f"{tag}_oof_full_tx.npy"
    full_tx = np.load(tx_cache) if tx_cache.exists() else forecast_future_transactions(npanel, data_dir, n_jobs=8)
    hist = _DistCountPanelHistoryV20(npanel, data_dir, n_jobs=8, full_tx=full_tx)
    X_tr, y_tr, mu_tr, sw_tr, h_tr, X_te, mu_te, h_te, cat_cols = build_flat_v20(
        npanel, data_dir, n_store_days=24000, seed=2001, n_jobs=8, hist=hist
    )
    print(f"  [DistCount V20 Flat] X_tr={X_tr.shape} built in {time.perf_counter()-t0:.1f}s ({recs})", flush=True)

    if need_lgb:
        t1 = time.perf_counter()
        with CpuMonitor() as mon:
            p_lgb = predict_dp_v20_horizonsplit_lgbm(
                X_tr, y_tr, mu_tr, sw_tr, h_tr, X_te, mu_te, h_te, cat_cols, n_jobs=None, seeds=(2011,)
            )
        arr_lgb = (
            np.log1p(align_panel_predictions(np.expm1(np.clip(p_lgb, 0.0, 18.0)).reshape(npanel.horizon, -1), npanel, fu_df))
            * p_open
        )
        np.save(c20 / f"{tag}_DirectPanelV20_HorizonSplit_LGBM.npy", arr_lgb)
        dt = time.perf_counter() - t1
        msg = f"  [DirectPanelV20_HorizonSplit_LGBM  ] {dt:5.1f}s (CPU avg={mon.avg:4.1f}% p90={mon.p90:4.1f}%)"
        if has_y:
            msg += f" | ALL33={rmsle(y_true, np.expm1(arr_lgb)):.5f} | 32fam={rmsle(y_true[~m_sch], np.expm1(arr_lgb[~m_sch])):.5f}"
        print(msg, flush=True)
        gc.collect()

    if need_xgb:
        t1 = time.perf_counter()
        with CpuMonitor() as mon:
            p_xgb = predict_dp_v20_horizonsplit_xgb(
                X_tr, y_tr, mu_tr, sw_tr, h_tr, X_te, mu_te, h_te, cat_cols, n_jobs=None, seed=2041
            )
        arr_xgb = (
            np.log1p(align_panel_predictions(np.expm1(np.clip(p_xgb, 0.0, 18.0)).reshape(npanel.horizon, -1), npanel, fu_df))
            * p_open
        )
        np.save(c20 / f"{tag}_DirectPanelV20_HorizonSplit_XGB.npy", arr_xgb)
        dt = time.perf_counter() - t1
        msg = f"  [DirectPanelV20_HorizonSplit_XGB   ] {dt:5.1f}s (CPU avg={mon.avg:4.1f}% p90={mon.p90:4.1f}%)"
        if has_y:
            msg += f" | ALL33={rmsle(y_true, np.expm1(arr_xgb)):.5f} | 32fam={rmsle(y_true[~m_sch], np.expm1(arr_xgb[~m_sch])):.5f}"
        print(msg, flush=True)
        gc.collect()

    del hist, X_tr, y_tr, mu_tr, sw_tr, h_tr, X_te, mu_te, h_te, npanel
    gc.collect()


def run_v20_global_neural_phases(
    specs: list[dict],
    data_dir: Path,
    c9: Path,
    c19: Path,
    c20: Path,
    neural_workers: int,
    neural_threads: int,
    school_workers: int,
    force: bool,
) -> None:
    """Phase 2A & 2B: Global Cross-Cutoff 100%-CPU Neural Queues (zero cutoff barriers, zero idle Wave-2 cores!)."""
    c20.mkdir(parents=True, exist_ok=True)

    # Identify all missing SCHOOL and Medium-Neural work across ALL cutoffs at once
    school_jobs: list[tuple[str, int, tuple]] = []
    school_needed_tags: dict[str, tuple[bool, bool, bool]] = {}
    neural_jobs: list[tuple[str, str, int, Path]] = []
    panel_cache: dict[str, tuple[NeuralPanelData, pd.DataFrame, np.ndarray, np.ndarray]] = {}

    for spec in specs:
        tag = spec["tag"]
        tr_df, fu_df = spec["train_df"], spec["future_df"]
        p_open = np.clip(np.load(c9 / f"{tag}_p_open.npy"), 0.0, 1.0)
        need_s1 = force or not (c20 / f"{tag}_SCHOOL_NeuralExtrap_V20.npy").exists()
        need_s2 = force or not (c20 / f"{tag}_SCHOOL_NeuralExtrap_V20_b2.npy").exists()
        need_s10 = force or not (c20 / f"{tag}_SCHOOL_NeuralExtrap_V20_MS10.npy").exists()
        school_needed_tags[tag] = (need_s1, need_s2, need_s10)

        tag_njobs = []
        # Longest-first order: TxCrossFam_DistH (~380s) before StoreDecomp_DistH (~290s)
        for kind in ("V20_TxCrossFam_DistH", "V20_StoreDecomp_DistH"):
            for sd in V20_NEURAL_SEEDS[kind]:
                cp = c20 / f"{tag}_{kind}_s{sd}.npy"
                if force or not cp.exists():
                    tag_njobs.append((tag, kind, sd, cp))
        neural_jobs.extend(tag_njobs)

        if need_s1 or need_s2 or tag_njobs:
            npanel_raw, _ = build_neural_panel(tr_df, fu_df, repair_promo=False)
            npanel, _ = repair_panel_v19(npanel_raw, repair_history=True)
            del npanel_raw
            full_tx = np.load(c19 / f"{tag}_oof_full_tx.npy")
            panel_cache[tag] = (npanel, fu_df, p_open, full_tx)

            if need_s1 or need_s2:
                tensors = prepare_school_neural_extrap_tensors(npanel, data_dir, full_tx)
                if need_s1:
                    for sd in SCHOOL_NE_SEEDS_1:
                        school_jobs.append((tag, 1, (sd, 1400, *tensors)))
                if need_s2:
                    for sd in SCHOOL_NE_SEEDS_2:
                        school_jobs.append((tag, 2, (sd, 1400, *tensors)))

    # --- Phase 2A: Global Cross-Cutoff SCHOOL_NeuralExtrap_V20_MS10 (up to 16w x 1t = 100% CPU!) ---
    if school_jobs:
        eff_sw = min(len(school_jobs), school_workers)
        print(f"\n==================== V20 PHASE 2A (SCHOOL GLOBAL QUEUE: {len(school_jobs)} seeds @ {eff_sw}w x 1t) ====================", flush=True)
        t0 = time.perf_counter()
        acc: dict[tuple[str, int], list[np.ndarray]] = {}
        with CpuMonitor() as mon:
            with ProcessPoolExecutor(max_workers=eff_sw, initializer=pin_worker_threads, initargs=(1,)) as ex:
                futs = [ex.submit(_v20_school_seed_worker, tag, bid, payload) for tag, bid, payload in school_jobs]
                for f in as_completed(futs):
                    tag, bid, _sd, pred_flat = f.result()
                    acc.setdefault((tag, bid), []).append(pred_flat)
        dt = time.perf_counter() - t0
        print(f"  [SCHOOL Global Pool] {len(school_jobs)} seeds finished in {dt:.1f}s (CPU avg={mon.avg:4.1f}% p90={mon.p90:4.1f}%)", flush=True)

        for tag, (need_s1, need_s2, need_s10) in school_needed_tags.items():
            if not (need_s1 or need_s2 or need_s10):
                continue
            if tag in panel_cache:
                npanel, fu_df, p_open, _ = panel_cache[tag]
                m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
                fu_sch = fu_df.loc[m_sch, ["date", "store_nbr"]]
                d_map = {pd.Timestamp(d): idx for idx, d in enumerate(npanel.dates[npanel.cutoff : npanel.cutoff + npanel.horizon])}
                s_map = {int(s): idx for idx, s in enumerate(npanel.stores)}
                di = fu_sch["date"].map(d_map).to_numpy()
                si = fu_sch["store_nbr"].map(s_map).to_numpy()

                for bid, fname in [(1, f"{tag}_SCHOOL_NeuralExtrap_V20.npy"), (2, f"{tag}_SCHOOL_NeuralExtrap_V20_b2.npy")]:
                    if (tag, bid) in acc:
                        p_grid = np.mean(acc[(tag, bid)], axis=0).reshape(npanel.horizon, npanel.n_stores)
                        arr_full = np.zeros(len(fu_df), dtype=np.float64)
                        arr_full[m_sch] = np.clip(p_grid[di, si], 0.0, 12.0) * p_open[m_sch]
                        np.save(c20 / fname, arr_full)
            s10 = 0.5 * (np.load(c20 / f"{tag}_SCHOOL_NeuralExtrap_V20.npy") + np.load(c20 / f"{tag}_SCHOOL_NeuralExtrap_V20_b2.npy"))
            np.save(c20 / f"{tag}_SCHOOL_NeuralExtrap_V20_MS10.npy", s10)

    # --- Phase 2B: Global Cross-Cutoff Medium Neural Suite (8w x 2t fp32 = 100% CPU, longest-first!) ---
    if neural_jobs:
        eff_nw = min(len(neural_jobs), neural_workers)
        print(
            f"\n==================== V20 PHASE 2B (NEURAL GLOBAL QUEUE: {len(neural_jobs)} seeds @ {eff_nw}w x {neural_threads}t) ====================",
            flush=True,
        )
        t0 = time.perf_counter()
        with CpuMonitor() as mon:
            with ProcessPoolExecutor(max_workers=eff_nw, initializer=pin_worker_threads, initargs=(neural_threads,)) as ex:
                futs = []
                for tag, kind, sd, cp in neural_jobs:
                    npanel, fu_df, p_open, full_tx = panel_cache[tag]
                    futs.append(ex.submit(_v20_neural_worker, tag, kind, sd, npanel, data_dir, fu_df, p_open, full_tx, cp, neural_threads))
                for f in as_completed(futs):
                    tag, kind, sd, dt_s, sc = f.result()
                    print(f"    [{tag.upper():4s} | {kind:22s} s={sd}] {dt_s:5.1f}s | ALL33={sc:.5f}", flush=True)
        dt = time.perf_counter() - t0
        print(f"  [Neural Global Pool] {len(neural_jobs)} seeds finished in {dt:.1f}s (CPU avg={mon.avg:4.1f}% p90={mon.p90:4.1f}%)", flush=True)

    # Summary report per cutoff
    for spec in specs:
        tag = spec["tag"]
        fu_df = spec["future_df"]
        if "sales" not in fu_df.columns:
            continue
        y_true = fu_df["sales"].to_numpy()
        m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        s10 = np.load(c20 / f"{tag}_SCHOOL_NeuralExtrap_V20_MS10.npy")
        print(f"  [{tag.upper():4s}] SCHOOL_NeuralExtrap_V20_MS10     | SCH={rmsle(y_true[m_sch], np.expm1(s10[m_sch])):.4f}", flush=True)
        for kind, sds in V20_NEURAL_SEEDS.items():
            arr = np.mean([np.load(c20 / f"{tag}_{kind}_s{sd}.npy") for sd in sds], axis=0)
            print(
                f"  [{tag.upper():4s}] {V20_NEURAL_NAMES[kind]:32s} | ALL33={rmsle(y_true, np.expm1(arr)):.5f} | "
                f"32fam={rmsle(y_true[~m_sch], np.expm1(arr[~m_sch])):.5f} | SCH={rmsle(y_true[m_sch], np.expm1(arr[m_sch])):.4f}",
                flush=True,
            )


def main():
    plan = recommend_cpu_plan()
    parser = argparse.ArgumentParser(description="Sprint v20 Breakthrough Pipeline (100%-CPU Edition).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=plan.neural_medium[0], help=f"Neural workers (auto={plan.neural_medium[0]})")
    parser.add_argument("--threads", type=int, default=plan.neural_medium[1], help=f"Threads/neural worker (auto={plan.neural_medium[1]})")
    parser.add_argument("--school-workers", type=int, default=plan.neural_small[0], help=f"SCHOOL MLP workers (auto={plan.neural_small[0]})")
    parser.add_argument("--cutoffs", nargs="+", default=["val1", "val2", "test", "kag"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    print(f"[CPU PLAN] {plan.summary()}", flush=True)
    t_all = time.perf_counter()
    cutoffs = build_cutoffs(args.data_dir)
    want = set(args.cutoffs)
    selected = [spec for spec in cutoffs if spec["tag"] in want]
    c9 = Path("submissions/cache_v9")
    c19 = Path("submissions/cache_v19")
    c20 = Path("submissions/cache_v20")

    # Phase 1: ALL 100%-CPU ThreadPool GBDTs across all cutoffs FIRST (zero Windows PyTorch/LightGBM OpenMP collision!)
    for spec in selected:
        run_v20_cutoff_gbdt(spec, args.data_dir, c9, c19, c20, args.force)

    # Phase 2: Global Cross-Cutoff 100%-CPU PyTorch queues (Phase 2A SCHOOL @ 16w×1t, Phase 2B Medium @ 8w×2t)
    run_v20_global_neural_phases(
        selected, args.data_dir, c9, c19, c20, args.workers, args.threads, args.school_workers, args.force
    )
    gc.collect()
    print(f"\n[DONE] Sprint v20 (100%-CPU Edition) complete in {(time.perf_counter()-t_all)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

"""Sprint v22 Breakthrough Production Pipeline — 100%-CPU Optimized & Fully Resumable!

Trains & caches ALL 7 OOS-Proven V22 Breakthrough Pillars across `val1, val2, test, kag` in `submissions/cache_v22/`:
  - Phase 1 (GBDT BEFORE PyTorch, ThreadPool 100% CPU):
      1. ByFamV22_HolPromo_LGBM      (33 per-family LGBM on _V22SuperHistory, 8w x 2t)
      2. ByFamV22_HolPromo_XGB       (33 per-family XGB on _V22SuperHistory, 4w x 4t)
      3. ByFamV22_HolPromo_CatBoost  (33 per-family CatBoost on _V22SuperHistory, 4w x 4t)
  - Phase 2A (Small Neural MLP, 10w x 1t):
      4. SCHOOL_V22_HuberExtrap_Net_MS10 (10-seed Huber+MSE Hurdle SCHOOL Extrapolator)
  - Phase 2B (Per-Family Neural ResMLP, 12w x 1t):
      5. ByFamV22_RegResMLP_MS5      (33 per-family Zero-Bias Pure-MSE Hurdle ResMLPs, 5 seeds each!)
  - Phase 2C (Global Cross-Cutoff NeuralHeavy Queue, 4w x 4t = ~10 GB RAM safe, 94%+ CPU):
      6. Neural_V22_StoreDecomp_HolPromo_MS4 (4 seeds on _V22SuperHistory)
      7. Neural_V22_TxCrossFam_HolPromo_MS3  (3 seeds on _V22SuperHistory)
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
from src.v22_pillars import (
    _V22SuperHistory,
    build_v22_byfam_and_global_pack,
    predict_byfam_v22_catboost,
    predict_byfam_v22_lgbm,
    predict_byfam_v22_regresmlp_ms5,
    predict_byfam_v22_xgb,
    predict_school_v22_huber_extrap_ms10,
    predict_v22_store_decomp_holpromo,
    predict_v22_tx_crossfam_holpromo,
)
from train_v9 import build_cutoffs

V22_BYFAM_GBDT_NAMES = [
    "ByFamV22_HolPromo_LGBM",
    "ByFamV22_HolPromo_XGB",
    "ByFamV22_HolPromo_CatBoost",
]

V22_NEURAL_SEEDS = {
    "V22_StoreDecomp_HolPromo": [22101, 22102, 22103, 22104],
    "V22_TxCrossFam_HolPromo": [22301, 22302, 22303],
}

V22_NEURAL_NAMES = {
    "V22_StoreDecomp_HolPromo": "Neural_V22_StoreDecomp_HolPromo_MS4",
    "V22_TxCrossFam_HolPromo": "Neural_V22_TxCrossFam_HolPromo_MS3",
}


def _align_school(pred_hs: np.ndarray, npanel: NeuralPanelData, fu_df: pd.DataFrame, p_open: np.ndarray) -> np.ndarray:
    H, S, F_n = npanel.horizon, npanel.n_stores, npanel.n_families
    fam_idx = list(npanel.families).index("SCHOOL AND OFFICE SUPPLIES")
    grid = np.zeros((H, S, F_n), dtype=np.float64)
    grid[:, :, fam_idx] = np.expm1(np.clip(pred_hs.reshape(H, S), 0.0, 14.0))
    return np.log1p(align_panel_predictions(grid.reshape(H, S * F_n), npanel, fu_df)) * p_open


def _v22_heavy_neural_worker(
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
    if kind == "V22_StoreDecomp_HolPromo":
        raw = predict_v22_store_decomp_holpromo(npanel, data_dir, full_tx=full_tx, seed=seed, steps=4000, samples=104000, threads=threads)
    elif kind == "V22_TxCrossFam_HolPromo":
        raw = predict_v22_tx_crossfam_holpromo(npanel, data_dir, full_tx=full_tx, seed=seed, steps=4000, samples=104000, threads=threads)
    else:
        raise ValueError(f"Unknown V22 neural kind: {kind}")
    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = float("nan")
    if "sales" in fu_df.columns:
        m32 = fu_df["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"
        sc = rmsle(fu_df["sales"].to_numpy()[m32], np.expm1(arr[m32]))
    return tag, kind, seed, dt, sc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--tags", nargs="+", default=["val1", "val2", "test", "kag"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    c9 = Path("submissions/cache_v9")
    c19 = Path("submissions/cache_v19")
    c22 = Path("submissions/cache_v22")
    c22.mkdir(parents=True, exist_ok=True)

    cutoffs = [s for s in build_cutoffs(args.data_dir) if s["tag"] in args.tags]
    plan = recommend_cpu_plan()
    print(f"[CPU PLAN] heavy={plan.neural_medium} | lgbm={plan.lgbm_pool} | xgb={plan.xgb_pool} | cb={plan.catboost_pool}", flush=True)

    # Pre-build repaired panels & load OOF full_tx + p_open
    panels, full_txs, p_opens, fu_dfs = {}, {}, {}, {}
    for spec in cutoffs:
        tag = spec["tag"]
        tr_df, fu_df = spec["train_df"], spec["future_df"]
        npanel_raw, _ = build_neural_panel(tr_df, fu_df, repair_promo=False)
        npanel, _ = repair_panel_v19(npanel_raw, repair_history=True)
        del npanel_raw
        tx_cache = c19 / f"{tag}_oof_full_tx.npy"
        full_tx = np.load(tx_cache) if tx_cache.exists() else forecast_future_transactions(npanel, args.data_dir, n_jobs=8)
        panels[tag] = npanel
        full_txs[tag] = full_tx
        p_opens[tag] = np.clip(np.load(c9 / f"{tag}_p_open.npy"), 0.0, 1.0)
        fu_dfs[tag] = fu_df

    # ---------------- PHASE 1: ByFamV22 GBDT Trio (BEFORE PyTorch!) ----------------
    print("\n================ PHASE 1: ByFamV22_HolPromo GBDT TRIO (BEFORE PyTorch) ================", flush=True)
    for tag in args.tags:
        need = [nm for nm in V22_BYFAM_GBDT_NAMES if args.force or not (c22 / f"{tag}_{nm}.npy").exists()]
        if not need:
            print(f"  [{tag.upper()} ByFamV22 GBDT Trio] already cached!", flush=True)
            continue
        t0 = time.perf_counter()
        hist = _V22SuperHistory(panels[tag], args.data_dir, n_jobs=8, full_tx=full_txs[tag])
        pack = build_v22_byfam_and_global_pack(hist, n_store_days=30000, seed=2211)
        print(f"  [{tag.upper()}] Built _V22SuperHistory pack in {time.perf_counter()-t0:.1f}s -> running {need}", flush=True)
        fu_df = fu_dfs[tag]
        has_y = "sales" in fu_df.columns
        m32 = fu_df["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"
        for nm, fn in [
            ("ByFamV22_HolPromo_LGBM", lambda: predict_byfam_v22_lgbm(pack, seed=2231)),
            ("ByFamV22_HolPromo_XGB", lambda: predict_byfam_v22_xgb(pack, seed=2241)),
            ("ByFamV22_HolPromo_CatBoost", lambda: predict_byfam_v22_catboost(pack, seed=2251)),
        ]:
            if nm not in need:
                continue
            t1 = time.perf_counter()
            with CpuMonitor() as mon:
                raw_log = fn()
            arr = np.log1p(align_panel_predictions(np.expm1(np.clip(raw_log, 0.0, 18.0)), panels[tag], fu_df)) * p_opens[tag]
            np.save(c22 / f"{tag}_{nm}.npy", arr)
            msg = f"  [{tag.upper()} {nm:28s}] {time.perf_counter()-t1:5.1f}s (CPU avg={mon.avg:4.1f}% p90={mon.p90:4.1f}%)"
            if has_y:
                msg += f" | 32fam={rmsle(fu_df['sales'].to_numpy()[m32], np.expm1(arr[m32])):.5f}"
            print(msg, flush=True)
            gc.collect()
        del hist, pack
        gc.collect()

    # ---------------- PHASE 2A: SCHOOL_V22_HuberExtrap_Net_MS10 ----------------
    print("\n================ PHASE 2A: SCHOOL_V22_HuberExtrap_Net_MS10 ================", flush=True)
    for tag in args.tags:
        cp = c22 / f"{tag}_SCHOOL_V22_HuberExtrap_Net_MS10.npy"
        if not args.force and cp.exists():
            print(f"  [{tag.upper()} SCHOOL_V22_HuberExtrap_Net_MS10] already cached!", flush=True)
            continue
        t1 = time.perf_counter()
        raw_sch = predict_school_v22_huber_extrap_ms10(panels[tag], args.data_dir, full_tx=full_txs[tag])
        arr_sch = _align_school(raw_sch, panels[tag], fu_dfs[tag], p_opens[tag])
        np.save(cp, arr_sch)
        msg = f"  [{tag.upper()} SCHOOL_V22_HuberExtrap_Net_MS10] {time.perf_counter()-t1:5.1f}s"
        if "sales" in fu_dfs[tag].columns:
            ms = fu_dfs[tag]["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
            msg += f" | SCH={rmsle(fu_dfs[tag]['sales'].to_numpy()[ms], np.expm1(arr_sch[ms])):.4f}"
        print(msg, flush=True)

    # ---------------- PHASE 2B: ByFamV22_RegResMLP_MS5 (12w x 1t = 100% CPU!) ----------------
    print("\n================ PHASE 2B: ByFamV22_RegResMLP_MS5 (33 Per-Fam Zero-Bias MLPs, 5 seeds) ================", flush=True)
    for tag in args.tags:
        cp = c22 / f"{tag}_ByFamV22_RegResMLP_MS5.npy"
        if not args.force and cp.exists():
            print(f"  [{tag.upper()} ByFamV22_RegResMLP_MS5] already cached!", flush=True)
            continue
        t1 = time.perf_counter()
        hist = _V22SuperHistory(panels[tag], args.data_dir, n_jobs=8, full_tx=full_txs[tag])
        pack = build_v22_byfam_and_global_pack(hist, n_store_days=30000, seed=2211)
        with CpuMonitor() as mon:
            raw_log = predict_byfam_v22_regresmlp_ms5(pack, hist, max_workers=12)
        arr = np.log1p(align_panel_predictions(np.expm1(np.clip(raw_log, 0.0, 18.0)), panels[tag], fu_dfs[tag])) * p_opens[tag]
        np.save(cp, arr)
        msg = f"  [{tag.upper()} ByFamV22_RegResMLP_MS5] {time.perf_counter()-t1:5.1f}s (CPU avg={mon.avg:4.1f}% p90={mon.p90:4.1f}%)"
        if "sales" in fu_dfs[tag].columns:
            m32 = fu_dfs[tag]["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"
            yl = np.log1p(np.clip(fu_dfs[tag]["sales"].to_numpy()[m32], 0, None))
            msg += f" | 32fam={rmsle(fu_dfs[tag]['sales'].to_numpy()[m32], np.expm1(arr[m32])):.5f} | bias={(arr[m32]-yl).mean():+.4f}"
        print(msg, flush=True)
        del hist, pack
        gc.collect()

    # ---------------- PHASE 2C: Global Cross-Cutoff 4w x 4t Heavy Neural Queue ----------------
    jobs = []
    for tag in args.tags:
        for kind, sds in V22_NEURAL_SEEDS.items():
            for sd in sds:
                cp = c22 / f"{tag}_{kind}_s{sd}.npy"
                if args.force or not cp.exists():
                    jobs.append((tag, kind, sd, cp))
    print(f"\n================ PHASE 2C: GLOBAL 4w x 4t NEURAL QUEUE ({len(jobs)} remaining seeds) ================", flush=True)
    if jobs:
        nw, nt = plan.neural_medium
        with CpuMonitor() as mon:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                futs = [
                    ex.submit(
                        _v22_heavy_neural_worker,
                        tag, kind, sd, panels[tag], args.data_dir, fu_dfs[tag], p_opens[tag], full_txs[tag], cp, nt
                    )
                    for tag, kind, sd, cp in jobs
                ]
                done_cnt = 0
                for fut in as_completed(futs):
                    tag, kind, sd, dt, sc = fut.result()
                    done_cnt += 1
                    print(f"  [{done_cnt:2d}/{len(jobs)}] {tag.upper():4s} {kind:26s} s{sd} | {dt:5.1f}s | 32fam={sc:.5f}", flush=True)
        print(f"  [PHASE 2C DONE] CPU avg={mon.avg:.1f}% p90={mon.p90:.1f}%", flush=True)

    # Print MS averages summary on VAL2 & TEST!
    print("\n================ V22 MULTI-SEED SUMMARY (VAL2 & TEST 32fam) ================", flush=True)
    for kind, sds in V22_NEURAL_SEEDS.items():
        scs = []
        for t in ("val2", "test"):
            if t not in fu_dfs:
                continue
            avg = np.mean([np.load(c22 / f"{t}_{kind}_s{sd}.npy") for sd in sds], axis=0)
            m32 = fu_dfs[t]["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"
            scs.append(rmsle(fu_dfs[t]["sales"].to_numpy()[m32], np.expm1(avg[m32])))
        if len(scs) == 2:
            print(f"  {V22_NEURAL_NAMES[kind]:38s} | V2={scs[0]:.5f} TE={scs[1]:.5f} M23={0.5*(scs[0]+scs[1]):.5f}", flush=True)

    print(f"\nALL V22 PRODUCTION TRAINING COMPLETE in {(time.perf_counter()-t_start)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

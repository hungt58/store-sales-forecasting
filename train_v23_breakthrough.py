"""Sprint v23 Master 100%-CPU Resumable Pipeline — ALL 5 Orthogonal Pillars!

Phase 1 (GBDT BEFORE PyTorch, 16 threads = ~95-100% CPU):
  - Pillar 2: `V23_Recent2017_Resid_LGBM`, `V23_Recent2017_Resid_CatBoost`, `V23_Recent2017_ByFam_LGBM`
  - Pillar 4B: `V23_StoreDayLevel` (Hierarchical Top-Down Store x Day 32fam Level Forecaster)

Phase 2 (ProcessPoolExecutor 12w x 1t = ~95-100% CPU):
  - Pillar 1: `SCHOOL_V23_PromoDeltaRidge` + `SCHOOL_V23_DualAnchorNet_MS12` (skips cached aug15/aug16/val1/val2!)

Phase 3 (ProcessPoolExecutor 4w x 4t = ~95-100% CPU, ~8-10 GB RAM):
  - Pillar 5: `V23_StructSplineFactor_MS4` (Upgraded Pure-MSE 4Y Spline-Harmonic-Factor)
  - Pillar 3: `V23_BayesDiscreteCount_MS4` (13-Atom Discrete Count PMF + Ordinal CDF + Tail Head)
  - Pillar 4A: `V23_WaveNetSeq91_MS4`      (Favorita 2nd-Place Gated Dilated Causal WaveNet 91d -> 16d)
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

from src.cpu_runtime import CpuMonitor, pin_worker_threads
from src.metrics import rmsle
from src.neural_models import NeuralPanelData, align_panel_predictions, build_neural_panel
from src.v19_core import forecast_future_transactions, repair_panel_v19
from src.v23_discrete_count import predict_v23_bayes_discrete_count
from src.v23_recent2017 import predict_v23_recent2017_suite
from src.v23_school import predict_school_v23_dual_anchor_ms12, predict_school_v23_promo_delta_ridge
from src.v23_spline_harmonic import predict_v23_struct_spline_factor
from src.v23_wavenet_hier import predict_v23_store_day_level, predict_v23_wavenet_seq91
from train_v9 import build_cutoffs

V23_RECENT_NAMES = [
    "V23_Recent2017_Resid_LGBM",
    "V23_Recent2017_Resid_CatBoost",
    "V23_Recent2017_ByFam_LGBM",
]

V23_NEURAL_SEEDS = {
    "V23_StructSplineFactor": [23701, 23702, 23703, 23704],
    "V23_BayesDiscreteCount": [23401, 23402, 23403, 23404],
    "V23_WaveNetSeq91": [23501, 23502, 23503, 23504],
}


def _align_school(pred_hs: np.ndarray, npanel: NeuralPanelData, fu_df: pd.DataFrame, p_open: np.ndarray) -> np.ndarray:
    H, S, F_n = npanel.horizon, npanel.n_stores, npanel.n_families
    fam_idx = list(npanel.families).index("SCHOOL AND OFFICE SUPPLIES")
    grid = np.zeros((H, S, F_n), dtype=np.float64)
    grid[:, :, fam_idx] = np.expm1(np.clip(pred_hs.reshape(H, S), 0.0, 14.0))
    return np.log1p(align_panel_predictions(grid.reshape(H, S * F_n), npanel, fu_df)) * p_open


def _v23_neural_worker(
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
    if kind == "V23_StructSplineFactor":
        raw = predict_v23_struct_spline_factor(npanel, data_dir, full_tx=full_tx, seed=seed, steps=1600, lookback_days=1400, threads=threads)
    elif kind == "V23_BayesDiscreteCount":
        raw = predict_v23_bayes_discrete_count(npanel, data_dir, full_tx=full_tx, seed=seed, steps=3400, n_store_days=26000, threads=threads)
    elif kind == "V23_WaveNetSeq91":
        raw = predict_v23_wavenet_seq91(npanel, data_dir, full_tx=full_tx, seed=seed, steps=3200, threads=threads)
    else:
        raise ValueError(f"Unknown kind: {kind}")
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
    parser.add_argument("--kinds", nargs="+", default=["V23_StructSplineFactor", "V23_BayesDiscreteCount", "V23_WaveNetSeq91"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    c9 = Path("submissions/cache_v9")
    c19 = Path("submissions/cache_v19")
    c23 = Path("submissions/cache_v23")
    c23.mkdir(parents=True, exist_ok=True)

    cutoffs = [s for s in build_cutoffs(args.data_dir) if s["tag"] in args.tags]
    panels, full_txs, p_opens, fu_dfs = {}, {}, {}, {}
    for spec in cutoffs:
        tag = spec["tag"]
        tr_df, fu_df = spec["train_df"], spec["future_df"]
        npanel_raw, _ = build_neural_panel(tr_df, fu_df, repair_promo=False)
        npanel, _ = repair_panel_v19(npanel_raw, repair_history=True)
        del npanel_raw
        tx_cache = c19 / f"{tag}_oof_full_tx.npy"
        full_tx = np.load(tx_cache) if tx_cache.exists() else forecast_future_transactions(npanel, args.data_dir, n_jobs=16)
        panels[tag] = npanel
        full_txs[tag] = full_tx
        p_opens[tag] = np.clip(np.load(c9 / f"{tag}_p_open.npy"), 0.0, 1.0)
        fu_dfs[tag] = fu_df

    # ---------------- PHASE 1A: Recent-2017 Residual GBDT Suite (16 threads, BEFORE PyTorch!) ----------------
    print("\n================ PHASE 1A: RECENT-2017 RESIDUAL SUITE (16 threads) ================", flush=True)
    for tag in args.tags:
        need = [nm for nm in V23_RECENT_NAMES if args.force or not (c23 / f"{tag}_{nm}.npy").exists()]
        if not need:
            print(f"  [{tag:4s}] Recent2017 suite already cached!", flush=True)
            continue
        t0 = time.perf_counter()
        with CpuMonitor() as mon:
            res = predict_v23_recent2017_suite(panels[tag], args.data_dir, full_txs[tag], n_jobs=16)
        fu_df = fu_dfs[tag]
        m32 = fu_df["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"
        for nm, raw_sales in res.items():
            arr = np.log1p(align_panel_predictions(raw_sales, panels[tag], fu_df)) * p_opens[tag]
            np.save(c23 / f"{tag}_{nm}.npy", arr)
            if "sales" in fu_df.columns:
                y = fu_df["sales"].to_numpy()
                print(f"  [{tag:4s}] {nm:32s} | 32f={rmsle(y[m32], np.expm1(arr[m32])):.5f} ALL={rmsle(y, np.expm1(arr)):.5f}", flush=True)
            else:
                print(f"  [{tag:4s}] {nm:32s} | KAG mean_log={arr.mean():.4f} max={np.expm1(arr).max():.1f}", flush=True)
        print(f"  [{tag:4s}] done in {time.perf_counter()-t0:.1f}s | CPU avg={mon.avg:.1f}% p90={mon.p90:.1f}%", flush=True)
        gc.collect()

    # ---------------- PHASE 1B: Hierarchical Store-Day Level Forecaster (16 threads) ----------------
    print("\n================ PHASE 1B: HIERARCHICAL STORE-DAY LEVEL (16 threads) ================", flush=True)
    for tag in args.tags:
        cp = c23 / f"{tag}_V23_StoreDayLevel.npy"
        if cp.exists() and not args.force:
            print(f"  [{tag:4s}] V23_StoreDayLevel already cached!", flush=True)
            continue
        t0 = time.perf_counter()
        pred_hs = predict_v23_store_day_level(panels[tag], args.data_dir, full_txs[tag], n_jobs=16)
        np.save(cp, pred_hs)
        if "sales" in fu_dfs[tag].columns:
            fu = fu_dfs[tag]
            fu32 = fu[fu["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"].copy()
            fu32["y_log"] = np.log1p(fu32["sales"].to_numpy())
            gt = fu32.groupby(["date", "store_nbr"])["y_log"].mean().unstack().reindex(columns=panels[tag].stores).to_numpy()
            rmse_sd = float(np.sqrt(np.mean((gt - pred_hs) ** 2)))
            print(f"  [{tag:4s}] V23_StoreDayLevel RMSE={rmse_sd:.5f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            print(f"  [{tag:4s}] V23_StoreDayLevel KAG mean={pred_hs.mean():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ---------------- PHASE 2: SCHOOL V23 Specialists (ProcessPool 12w x 1t = 100% CPU!) ----------------
    print("\n================ PHASE 2: SCHOOL V23 SPECIALISTS (ProcessPool 12w x 1t) ================", flush=True)
    for tag in args.tags:
        cp_r = c23 / f"{tag}_SCHOOL_V23_PromoDeltaRidge.npy"
        cp_n = c23 / f"{tag}_SCHOOL_V23_DualAnchorNet_MS12.npy"
        fu_df = fu_dfs[tag]
        m = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        if args.force or not cp_r.exists():
            p_r = _align_school(predict_school_v23_promo_delta_ridge(panels[tag], args.data_dir, full_tx=full_txs[tag]), panels[tag], fu_df, p_opens[tag])
            np.save(cp_r, p_r)
        else:
            p_r = np.load(cp_r)
        if args.force or not cp_n.exists():
            t0 = time.perf_counter()
            with CpuMonitor() as mon:
                p_n = _align_school(predict_school_v23_dual_anchor_ms12(panels[tag], args.data_dir, full_tx=full_txs[tag], max_workers=12), panels[tag], fu_df, p_opens[tag])
            np.save(cp_n, p_n)
            print(f"  [{tag:4s}] SCHOOL DualAnchorNet12 trained in {time.perf_counter()-t0:.1f}s | CPU avg={mon.avg:.1f}% p90={mon.p90:.1f}%", flush=True)
        else:
            p_n = np.load(cp_n)
        if "sales" in fu_df.columns:
            y = fu_df["sales"].to_numpy()[m]
            print(f"  [{tag:4s}] SCHOOL Ridge={rmsle(y, np.expm1(p_r[m])):.5f} | DualAnchorNet12={rmsle(y, np.expm1(p_n[m])):.5f} | Blend30/70={rmsle(y, np.expm1(0.3*p_r[m]+0.7*p_n[m])):.5f}", flush=True)
        else:
            print(f"  [{tag:4s}] SCHOOL KAG Ridge={p_r[m].mean():.4f} max={np.expm1(p_r[m]).max():.1f} | DualAnchor12={p_n[m].mean():.4f} max={np.expm1(p_n[m]).max():.1f}", flush=True)

    # ---------------- PHASE 3: Orthogonal Neural Queue (ProcessPool 4w x 4t = 100% CPU!) ----------------
    jobs = []
    for kind in args.kinds:
        for seed in V23_NEURAL_SEEDS[kind]:
            for tag in args.tags:
                cp = c23 / f"{tag}_{kind}_s{seed}.npy"
                if args.force or not cp.exists():
                    jobs.append((tag, kind, seed, cp))

    print(f"\n================ PHASE 3: ORTHOGONAL NEURAL QUEUE ({len(jobs)} jobs, {args.workers}w x {args.threads}t) ================", flush=True)
    if jobs:
        with CpuMonitor() as mon:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {
                    ex.submit(
                        _v23_neural_worker,
                        tag, kind, seed,
                        panels[tag], args.data_dir, fu_dfs[tag], p_opens[tag], full_txs[tag],
                        cp, args.threads,
                    ): (tag, kind, seed)
                    for (tag, kind, seed, cp) in jobs
                }
                for fut in as_completed(futs):
                    tag, kind, seed, dt, sc = fut.result()
                    sc_str = f"32f={sc:.5f}" if np.isfinite(sc) else "KAG"
                    print(f"  [DONE] {tag:4s} {kind:24s} s{seed} | {sc_str} ({dt:.1f}s)", flush=True)
        print(f"  [CPU] avg={mon.avg:.1f}% p90={mon.p90:.1f}% peak={mon.peak:.1f}%", flush=True)

    # Multi-seed summary
    print("\n================ V23 NEURAL MULTI-SEED SUMMARY ================", flush=True)
    for kind in args.kinds:
        sds = V23_NEURAL_SEEDS[kind]
        scores = {}
        for tag in args.tags:
            if all((c23 / f"{tag}_{kind}_s{sd}.npy").exists() for sd in sds):
                arr = np.mean([np.load(c23 / f"{tag}_{kind}_s{sd}.npy") for sd in sds], axis=0)
                if "sales" in fu_dfs[tag].columns:
                    m32 = fu_dfs[tag]["family"].to_numpy() != "SCHOOL AND OFFICE SUPPLIES"
                    scores[tag] = rmsle(fu_dfs[tag]["sales"].to_numpy()[m32], np.expm1(arr[m32]))
        if scores:
            m23 = 0.5 * (scores.get("val2", np.nan) + scores.get("test", np.nan))
            print(f"  {kind}_MS{len(sds):d} | V1={scores.get('val1', np.nan):.5f} V2={scores.get('val2', np.nan):.5f} TE={scores.get('test', np.nan):.5f} M23={m23:.5f}", flush=True)

    print(f"\n[ALL V23 PILLARS COMPLETE in {(time.perf_counter()-t_start)/60.0:.2f} min]", flush=True)


if __name__ == "__main__":
    main()

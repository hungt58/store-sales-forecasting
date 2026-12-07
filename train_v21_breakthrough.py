"""Sprint v21 Breakthrough Pipeline — Upgrading the 72% Orthogonal Wing + Zero-Bias DistH Anchor (100%-CPU!).

Attacks the exact 2 highest-leverage orthogonal breakthroughs uncovered after v20d (0.36624 LB):
  Phase 1 (100%-CPU GBDT BEFORE PyTorch — 4 cutoffs in parallel @ 4w x 4t = 16t!):
    Upgrades the #2, #3, #8 highest-weighted v18 orthogonal branches (`r=0.965`, 17.5% of v18 weight!)
    which previously ran on UNREPAIRED `onpromotion` (missing 2017-08-16 chain-wide zero promo,
    2017-08-17 [7,8,24,42], 2017-08-29 [8], and 210 historical partial blanks!):
      1. ByFamV21_Repaired_Scaled_LGBM_4Y      (2013-2017 4Y MinMax-scaled log1p, SchedulePredictorV2)
      2. ByFamV21_Repaired_Scaled_XGB_4Y       (2013-2017 4Y MinMax-scaled log1p, SchedulePredictorV2)
      3. ByFamV21_Repaired_Scaled_CatBoost_4Y  (NEW: 2013-2017 4Y MinMax-scaled CatBoost Oblivious Trees!)
      4. ByFamV21_Repaired_Unscaled_LGBM_2Y    (2015-2017 2Y Unscaled LGBM, SchedulePredictorV2)

  Phase 2 (Global Cross-Cutoff 8w x 2t fp32 100%-CPU PyTorch Queue — ZERO cutoff barriers!):
    Upgrades the lowest-correlation (`r=0.94-0.95`, 22% of v18 weight!) Structural Spline-Factor wing
    with SchedulePredictorV2 (`repair_panel_v19`) + adds the missing Zero-Bias Pure-MSE DistH Anchor:
      5. Neural_V21_DirectAnchor_DistH_MS4     (4 seeds: Pure-MSE Single-Head Anchor Gating + DistCount + Horizon FiLM + EMA)
      6. Neural_V21_HFV2_Full4Y_MS4            (4 seeds: 4Y Spline-Factor MSE + repair_panel_v19 + EQ + EMA)
      7. Neural_V21_HFV2_Full4Y_Huber_MS4      (4 seeds: 4Y Spline-Factor Huber + repair_panel_v19 + EQ + EMA)
      8. Neural_V21_FactorClean_MS4            (4 seeds: 920d Pure-L2 FactorNet + repair_panel_v19 + EQ + EMA)
      9. Neural_V21_HFV2_TxHuber_MS4           (4 seeds: 760d Short-Scale Huber Spline + repair_panel_v19 + EQ + EMA)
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
from src.features import build_sktime_panel
from src.metrics import rmsle
from src.models import (
    align_predictions_to_split,
    make_by_family_lgbm_forecaster,
    make_by_family_scaled_lgbm_forecaster,
    make_by_family_scaled_xgb_forecaster,
)
from src.neural_models import NeuralPanelData, align_panel_predictions
from src.v21_models import (
    make_by_family_scaled_catboost_forecaster,
    repair_split_promos_v21,
)
from train_v9 import build_cutoffs

V21_BYFAM_NAMES = [
    "ByFamV21_Repaired_Scaled_LGBM_4Y",
    "ByFamV21_Repaired_Scaled_XGB_4Y",
    "ByFamV21_Repaired_Scaled_CatBoost_4Y",
    "ByFamV21_Repaired_Unscaled_LGBM_2Y",
]

V21_NEURAL_SEEDS = {
    "V21_DirectAnchor_DistH": [2111, 3111, 4111, 5111],
    "V21_HFV2_Full4Y": [2121, 3121, 4121, 5121],
    "V21_HFV2_Full4Y_Huber": [2131, 3131, 4131, 5131],
    "V21_FactorClean": [2141, 3141, 4141, 5141],
    "V21_HFV2_TxHuber": [2151, 3151, 4151, 5151],
}

V21_NEURAL_NAMES = {
    "V21_DirectAnchor_DistH": "Neural_V21_DirectAnchor_DistH_MS4",
    "V21_HFV2_Full4Y": "Neural_V21_HFV2_Full4Y_MS4",
    "V21_HFV2_Full4Y_Huber": "Neural_V21_HFV2_Full4Y_Huber_MS4",
    "V21_FactorClean": "Neural_V21_FactorClean_MS4",
    "V21_HFV2_TxHuber": "Neural_V21_HFV2_TxHuber_MS4",
}


def _byfam_cutoff_worker(
    tag: str,
    tr_df: pd.DataFrame,
    fu_df: pd.DataFrame,
    data_dir: Path,
    c21: Path,
    n_jobs: int,
    force: bool,
) -> list[tuple[str, str, float, float, float]]:
    """Isolated process fitting all missing Repaired ByFam GBDTs for 1 cutoff @ n_jobs threads (4 cutoffs in parallel = 16t!)."""
    os.environ["OMP_NUM_THREADS"] = str(n_jobs)
    os.environ["MKL_NUM_THREADS"] = str(n_jobs)
    c21.mkdir(parents=True, exist_ok=True)

    need = [b for b in V21_BYFAM_NAMES if force or not (c21 / f"{tag}_{b}.npy").exists()]
    if not need:
        return []

    tr_rep, fu_rep, _npanel, recs = repair_split_promos_v21(tr_df, fu_df)
    has_y = "sales" in fu_df.columns
    y_true = fu_df["sales"].to_numpy() if has_y else None
    m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
    out_logs = []

    # 4Y panel shared across Scaled LGBM 4Y, Scaled XGB 4Y, Scaled CatBoost 4Y
    need_4y = [b for b in need if b.endswith("_4Y")]
    if need_4y:
        panel_4y = build_sktime_panel(tr_rep, fu_rep, start_date="2013-01-01", data_dir=data_dir)
        for bname in need_4y:
            t0 = time.perf_counter()
            if bname == "ByFamV21_Repaired_Scaled_LGBM_4Y":
                fc = make_by_family_scaled_lgbm_forecaster(recency_decay=0.55, n_jobs=n_jobs, force_col_wise=True)
            elif bname == "ByFamV21_Repaired_Scaled_XGB_4Y":
                fc = make_by_family_scaled_xgb_forecaster(recency_decay=0.55, n_jobs=n_jobs)
            elif bname == "ByFamV21_Repaired_Scaled_CatBoost_4Y":
                fc = make_by_family_scaled_catboost_forecaster(recency_decay=0.55, thread_count=n_jobs)
            else:
                raise ValueError(bname)
            fc.fit(y=panel_4y["y_train"], X=panel_4y["X_train"])
            y_pred = fc.predict(fh=panel_4y["fh"], X=panel_4y["X_future"])
            aligned = align_predictions_to_split(y_pred, fu_df)
            arr = np.log1p(np.clip(aligned["sales"].to_numpy(dtype=np.float64), 0.0, None))
            np.save(c21 / f"{tag}_{bname}.npy", arr)
            dt = time.perf_counter() - t0
            s_all = rmsle(y_true, np.expm1(arr)) if has_y else float("nan")
            s_32 = rmsle(y_true[~m_sch], np.expm1(arr[~m_sch])) if has_y else float("nan")
            out_logs.append((tag, bname, dt, s_all, s_32))
            del fc
            gc.collect()
        del panel_4y
        gc.collect()

    # 2Y panel for Unscaled LGBM 2Y
    if "ByFamV21_Repaired_Unscaled_LGBM_2Y" in need:
        t0 = time.perf_counter()
        panel_2y = build_sktime_panel(tr_rep, fu_rep, start_date="2015-06-01", data_dir=data_dir)
        fc = make_by_family_lgbm_forecaster(n_jobs=n_jobs, force_col_wise=True)
        fc.fit(y=panel_2y["y_train"], X=panel_2y["X_train"])
        y_pred = fc.predict(fh=panel_2y["fh"], X=panel_2y["X_future"])
        aligned = align_predictions_to_split(y_pred, fu_df)
        arr = np.log1p(np.clip(aligned["sales"].to_numpy(dtype=np.float64), 0.0, None))
        np.save(c21 / f"{tag}_ByFamV21_Repaired_Unscaled_LGBM_2Y.npy", arr)
        dt = time.perf_counter() - t0
        s_all = rmsle(y_true, np.expm1(arr)) if has_y else float("nan")
        s_32 = rmsle(y_true[~m_sch], np.expm1(arr[~m_sch])) if has_y else float("nan")
        out_logs.append((tag, "ByFamV21_Repaired_Unscaled_LGBM_2Y", dt, s_all, s_32))
        del fc, panel_2y
        gc.collect()

    return out_logs


def _v21_neural_worker(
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
    from src.v21_models import predict_v21_direct_anchor_disth
    from train_v16_multiscale_hf_sched import predict_neural_hfv2
    from train_v18_full4y_dpgbdt import predict_factor_clean, predict_hfv2_full4y

    t0 = time.perf_counter()
    if kind == "V21_DirectAnchor_DistH":
        raw = predict_v21_direct_anchor_disth(npanel, data_dir, seed=seed, steps=4000, samples=104000, threads=threads, full_tx=full_tx)
    elif kind == "V21_HFV2_Full4Y":
        raw = predict_hfv2_full4y(npanel, data_dir, seed=seed, spacing=36, use_huber=False, steps=3200, threads=threads)
    elif kind == "V21_HFV2_Full4Y_Huber":
        raw = predict_hfv2_full4y(npanel, data_dir, seed=seed, spacing=30, use_huber=True, steps=3200, threads=threads)
    elif kind == "V21_FactorClean":
        raw = predict_factor_clean(npanel, data_dir, seed=seed, steps=3000, threads=threads)
    elif kind == "V21_HFV2_TxHuber":
        raw = predict_neural_hfv2(npanel, data_dir, span=760, spacing=22, use_huber=True, steps=3100, seed=seed, threads=threads)
    else:
        raise ValueError(f"Unknown V21 neural kind: {kind}")

    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
    return tag, kind, seed, dt, sc


def main():
    plan = recommend_cpu_plan()
    parser = argparse.ArgumentParser(description="Sprint v21 Orthogonal Breakthrough Pipeline (100%-CPU).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=plan.neural_medium[0])
    parser.add_argument("--threads", type=int, default=plan.neural_medium[1])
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
    c21 = Path("submissions/cache_v21")
    c21.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PHASE 1: Repaired ByFam GBDTs across ALL cutoffs IN PARALLEL (4w x 4t = 16t!)
    # Runs BEFORE PyTorch initializes OpenMP/MKL in the main process!
    # =========================================================================
    gbdt_specs = [
        spec
        for spec in selected
        if any(args.force or not (c21 / f"{spec['tag']}_{b}.npy").exists() for b in V21_BYFAM_NAMES)
    ]
    if gbdt_specs:
        gbdt_w = min(len(gbdt_specs), 4)
        gbdt_t = max(1, plan.logical_cpus // gbdt_w)
        print(
            f"\n==================== V21 PHASE 1 (REPAIRED BYFAM GBDT: {len(gbdt_specs)} cutoffs @ {gbdt_w}w x {gbdt_t}t) ====================",
            flush=True,
        )
        t0 = time.perf_counter()
        with CpuMonitor() as mon:
            with ProcessPoolExecutor(max_workers=gbdt_w) as ex:
                futs = [
                    ex.submit(_byfam_cutoff_worker, spec["tag"], spec["train_df"], spec["future_df"], args.data_dir, c21, gbdt_t, args.force)
                    for spec in gbdt_specs
                ]
                for f in as_completed(futs):
                    for tag, bname, dt, s_all, s_32 in f.result():
                        print(f"  [{tag.upper():4s} | {bname:36s}] {dt:5.1f}s | ALL33={s_all:.5f} | 32fam={s_32:.5f}", flush=True)
        print(
            f"  [Phase 1 Complete] {(time.perf_counter()-t0)/60.0:.1f} min (CPU avg={mon.avg:4.1f}% p90={mon.p90:4.1f}% peak={mon.peak:4.1f}%)",
            flush=True,
        )
        gc.collect()

    # =========================================================================
    # PHASE 2A: Heavy Panel Neural Queue (V21_DirectAnchor_DistH @ 4w x 4t — RAM-safe ~10 GB, 100% CPU!)
    # PHASE 2B: Lightweight Spline-Factor Queue (64 seeds @ 8w x 2t — ~3.6 GB RAM, 100% CPU!)
    # =========================================================================
    heavy_jobs: list[tuple[str, str, int, Path]] = []
    light_jobs: list[tuple[str, str, int, Path]] = []
    panel_cache: dict[str, tuple[NeuralPanelData, pd.DataFrame, np.ndarray, np.ndarray]] = {}

    for spec in selected:
        tag = spec["tag"]
        for sd in V21_NEURAL_SEEDS["V21_DirectAnchor_DistH"]:
            cp = c21 / f"{tag}_V21_DirectAnchor_DistH_s{sd}.npy"
            if args.force or not cp.exists():
                heavy_jobs.append((tag, "V21_DirectAnchor_DistH", sd, cp))

    for kind in ("V21_HFV2_Full4Y_Huber", "V21_HFV2_Full4Y", "V21_FactorClean", "V21_HFV2_TxHuber"):
        for spec in selected:
            tag = spec["tag"]
            for sd in V21_NEURAL_SEEDS[kind]:
                cp = c21 / f"{tag}_{kind}_s{sd}.npy"
                if args.force or not cp.exists():
                    light_jobs.append((tag, kind, sd, cp))

    all_njobs = heavy_jobs + light_jobs
    if all_njobs:
        needed_tags = {tag for tag, *_ in all_njobs}
        for spec in selected:
            tag = spec["tag"]
            if tag in needed_tags:
                _, _, npanel, _ = repair_split_promos_v21(spec["train_df"], spec["future_df"])
                p_open = np.clip(np.load(c9 / f"{tag}_p_open.npy"), 0.0, 1.0)
                full_tx = np.load(c19 / f"{tag}_oof_full_tx.npy")
                panel_cache[tag] = (npanel, spec["future_df"], p_open, full_tx)

    for phase_lbl, jobs, w_cfg, t_cfg in [
        ("PHASE 2A (HEAVY PANEL NEURAL)", heavy_jobs, plan.neural_medium[0], plan.neural_medium[1]),
        ("PHASE 2B (SPLINE-FACTOR QUEUE)", light_jobs, plan.neural_light[0], plan.neural_light[1]),
    ]:
        if not jobs:
            continue
        eff_w = min(len(jobs), w_cfg)
        print(f"\n==================== V21 {phase_lbl}: {len(jobs)} seeds @ {eff_w}w x {t_cfg}t ====================", flush=True)
        t0 = time.perf_counter()
        done_cnt = 0
        with CpuMonitor() as mon:
            with ProcessPoolExecutor(max_workers=eff_w, initializer=pin_worker_threads, initargs=(t_cfg,)) as ex:
                futs = []
                for tag, kind, sd, cp in jobs:
                    npanel, fu_df, p_open, full_tx = panel_cache[tag]
                    futs.append(ex.submit(_v21_neural_worker, tag, kind, sd, npanel, args.data_dir, fu_df, p_open, full_tx, cp, t_cfg))
                for f in as_completed(futs):
                    tag, kind, sd, dt, sc = f.result()
                    done_cnt += 1
                    if done_cnt % 8 == 0 or kind == "V21_DirectAnchor_DistH" or done_cnt == len(jobs):
                        print(f"    [{done_cnt:2d}/{len(jobs)}] [{tag.upper():4s} | {kind:22s} s={sd}] {dt:5.1f}s | ALL33={sc:.5f}", flush=True)
        print(
            f"  [{phase_lbl} Complete] {(time.perf_counter()-t0)/60.0:.1f} min (CPU avg={mon.avg:4.1f}% p90={mon.p90:4.1f}% peak={mon.peak:4.1f}%)",
            flush=True,
        )
        gc.collect()

    # Final Scoreboard Summary across VAL1, VAL2, TEST
    print("\n================ V21 SINGLE-MODEL OOS SUMMARY ================", flush=True)
    for spec in selected:
        tag = spec["tag"]
        fu_df = spec["future_df"]
        if "sales" not in fu_df.columns:
            continue
        y_true = fu_df["sales"].to_numpy()
        m_sch = fu_df["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        print(f"  --- {tag.upper()} ---", flush=True)
        for bname in V21_BYFAM_NAMES:
            arr = np.load(c21 / f"{tag}_{bname}.npy")
            print(
                f"    {bname:36s} | ALL33={rmsle(y_true, np.expm1(arr)):.5f} | "
                f"32fam={rmsle(y_true[~m_sch], np.expm1(arr[~m_sch])):.5f} | SCH={rmsle(y_true[m_sch], np.expm1(arr[m_sch])):.4f}",
                flush=True,
            )
        for kind, sds in V21_NEURAL_SEEDS.items():
            arr = np.mean([np.load(c21 / f"{tag}_{kind}_s{sd}.npy") for sd in sds], axis=0)
            print(
                f"    {V21_NEURAL_NAMES[kind]:36s} | ALL33={rmsle(y_true, np.expm1(arr)):.5f} | "
                f"32fam={rmsle(y_true[~m_sch], np.expm1(arr[~m_sch])):.5f} | SCH={rmsle(y_true[m_sch], np.expm1(arr[m_sch])):.4f}",
                flush=True,
            )

    print(f"\n[DONE] Sprint v21 (100%-CPU) complete in {(time.perf_counter()-t_all)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

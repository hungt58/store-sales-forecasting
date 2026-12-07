"""Sprint v12: Đột phá phần Neural (chiếm ~62% trọng số) bằng Multi-Seed Bagging + Adaptive Spline Factor.

Chiến lược:
1. Tái sử dụng seed gốc của 4 nhánh Neural từ `submissions/cache_v9` và bổ sung thêm seed mới
   (cache từng seed trong `submissions/cache_v12`) rồi trung bình trên không gian `log1p`:
   - `Neural_Hurdle_MS3`        : 3 seeds (411 từ v9 + 1411, 2411)
   - `Neural_HurdleMatched_MS3` : 3 seeds (411 từ v9 + 1411, 2411)
   - `Neural_Factor_MS3`        : 3 seeds (161 từ v9 + 1161, 2161)
   - `Neural_Graph_MS2`         : 2 seeds (721 từ v9 + 1721)
2. Thêm nhánh Neural mới `Neural_Factor_Adaptive` (2 seeds: 561, 1561):
   - Nút spline dày hơn (`spacing=18` thay vì `27`) trên cửa sổ gần hơn (`span=480` thay vì `760`)
     để bắt nhanh biến động xu hướng sát cutoff.
3. Ghép với các nhánh GBDT đã cache của `v9`, `v10`, `v11` và đánh giá OOS chặt chẽ trên `val2` và `test`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import rmsle
from src.neural_models import (
    align_panel_predictions,
    build_neural_panel,
    predict_neural_factor,
    predict_neural_graph,
    predict_neural_hurdle,
)
from train_v9 import BRANCH_NAMES as V9_BRANCHES
from train_v9 import _run_or_load_npy, build_cutoffs
from train_v10 import fit_and_eval_subset

# Các seed mới cần train thêm cho mỗi nhánh Neural (seed 1 đã có trong cache_v9)
EXTRA_SEEDS = {
    "Neural_Hurdle": [1411, 2411],
    "Neural_HurdleMatched": [1411, 2411],
    "Neural_Factor": [1161, 2161],
    "Neural_Graph": [1721],
}
ADAPTIVE_FACTOR_SEEDS = [561, 1561]


def _run_seed_specs(
    tag: str,
    tr_df: pd.DataFrame,
    fu_df: pd.DataFrame,
    data_dir: Path,
    cache_v9: Path,
    cache_v12: Path,
    threads: int,
    force: bool,
    include_adaptive: bool = True,
) -> dict[str, np.ndarray]:
    """Train hoặc nạp cache từng seed Neural, trả về các nhánh Multi-Seed + Adaptive đã trung bình."""
    p_open = np.clip(np.load(cache_v9 / f"{tag}_p_open.npy"), 0.0, 1.0)

    needed_jobs: list[tuple[str, int, Path]] = []
    for bname, seeds in EXTRA_SEEDS.items():
        for sd in seeds:
            cpath = cache_v12 / f"{tag}_{bname}_s{sd}.npy"
            if force or not cpath.exists():
                needed_jobs.append((bname, sd, cpath))
    if include_adaptive:
        for sd in ADAPTIVE_FACTOR_SEEDS:
            cpath = cache_v12 / f"{tag}_Neural_Factor_Adaptive_s{sd}.npy"
            if force or not cpath.exists():
                needed_jobs.append(("Neural_Factor_Adaptive", sd, cpath))

    print(f"\n==================== V12 NEURAL CUTOFF [{tag.upper()}] ====================", flush=True)
    if needed_jobs:
        npanel, _ = build_neural_panel(tr_df, fu_df, repair_promo=True)
        for bname, sd, cpath in needed_jobs:
            t0 = time.perf_counter()

            def _compute(name=bname, seed=sd):
                if name == "Neural_Hurdle":
                    raw = predict_neural_hurdle(npanel, data_dir, matched=False, seed=seed, threads=threads)
                elif name == "Neural_HurdleMatched":
                    raw = predict_neural_hurdle(npanel, data_dir, matched=True, seed=seed, threads=threads)
                elif name == "Neural_Factor":
                    raw = predict_neural_factor(npanel, data_dir, seed=seed, threads=threads)
                elif name == "Neural_Graph":
                    raw = predict_neural_graph(npanel, data_dir, seed=seed, threads=threads)
                elif name == "Neural_Factor_Adaptive":
                    raw = predict_neural_factor(
                        npanel, data_dir, span=480, spacing=18, steps=2800, seed=seed, threads=threads
                    )
                else:
                    raise ValueError(f"Unknown branch: {name}")
                return np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open

            arr, _ = _run_or_load_npy(cpath, force, _compute)
            msg = f"  [{bname:24s} s={sd:4d}] {time.perf_counter() - t0:6.1f}s"
            if "sales" in fu_df.columns:
                msg += f" | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(arr)):.5f}"
            print(msg, flush=True)
        del npanel
        gc.collect()
    else:
        print("  Tất cả seed Neural cho cutoff này đã có trong cache.", flush=True)

    # Tổng hợp trung bình các seed trên không gian log1p
    out: dict[str, np.ndarray] = {}
    for bname, seeds in EXTRA_SEEDS.items():
        base_arr = np.load(cache_v9 / f"{tag}_{bname}.npy")
        arrs = [base_arr] + [np.load(cache_v12 / f"{tag}_{bname}_s{sd}.npy") for sd in seeds]
        ms_name = f"{bname}_MS{len(arrs)}"
        out[ms_name] = np.mean(arrs, axis=0)
        if "sales" in fu_df.columns:
            sc_base = rmsle(fu_df["sales"].to_numpy(), np.expm1(base_arr))
            sc_ms = rmsle(fu_df["sales"].to_numpy(), np.expm1(out[ms_name]))
            print(f"  => {ms_name:28s} | 1-seed={sc_base:.5f} -> MS={sc_ms:.5f} ({sc_ms - sc_base:+.5f})", flush=True)

    if include_adaptive:
        ad_arrs = [np.load(cache_v12 / f"{tag}_Neural_Factor_Adaptive_s{sd}.npy") for sd in ADAPTIVE_FACTOR_SEEDS]
        out["Neural_Factor_Adaptive"] = np.mean(ad_arrs, axis=0)
        if "sales" in fu_df.columns:
            sc_ad = rmsle(fu_df["sales"].to_numpy(), np.expm1(out["Neural_Factor_Adaptive"]))
            print(f"  => {'Neural_Factor_Adaptive':28s} | RMSLE={sc_ad:.5f}", flush=True)

    return out


def load_all_branches_for_cutoff(
    spec: dict,
    data_dir: Path,
    cache_v9: Path,
    cache_v10: Path,
    cache_v11: Path,
    cache_v12: Path,
    threads: int,
    force: bool,
    include_adaptive: bool = True,
) -> dict[str, np.ndarray]:
    tag = spec["tag"]
    preds: dict[str, np.ndarray] = {}
    for b in V9_BRANCHES:
        preds[b] = np.load(cache_v9 / f"{tag}_{b}.npy")
    for b in ["ByFam_Scaled_XGB", "ByFam_Scaled_LGBM_4Y"]:
        preds[b] = np.load(cache_v10 / f"{tag}_{b}.npy")
    for b in ["Global_Direct_LGBM", "ByFam_Direct_LGBM"]:
        preds[b] = np.load(cache_v11 / f"{tag}_{b}.npy")

    neural_ms = _run_seed_specs(
        tag=tag,
        tr_df=spec["train_df"],
        fu_df=spec["future_df"],
        data_dir=data_dir,
        cache_v9=cache_v9,
        cache_v12=cache_v12,
        threads=threads,
        force=force,
        include_adaptive=include_adaptive,
    )
    preds.update(neural_ms)
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint v12: Multi-Seed Neural + Adaptive Factor + v11 GBDT.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-v9", type=Path, default=Path("submissions/cache_v9"))
    parser.add_argument("--cache-v10", type=Path, default=Path("submissions/cache_v10"))
    parser.add_argument("--cache-v11", type=Path, default=Path("submissions/cache_v11"))
    parser.add_argument("--cache-v12", type=Path, default=Path("submissions/cache_v12"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v12_neural_ms.csv"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--l2", type=float, default=0.005)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    cutoffs = build_cutoffs(args.data_dir)
    all_preds: dict[str, dict[str, np.ndarray]] = {}
    all_dfs: dict[str, pd.DataFrame] = {}

    for spec in cutoffs[:3]:
        tag = spec["tag"]
        all_preds[tag] = load_all_branches_for_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            cache_v9=args.cache_v9,
            cache_v10=args.cache_v10,
            cache_v11=args.cache_v11,
            cache_v12=args.cache_v12,
            threads=args.threads,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    ms_neural = [
        "Neural_Hurdle_MS3",
        "Neural_HurdleMatched_MS3",
        "Neural_Factor_MS3",
        "Neural_Graph_MS2",
    ]
    gbdt_v9 = ["ByFam_Scaled_LGBM", "ByFam_Unscaled_LGBM"]
    gbdt_v11 = ["ByFam_Scaled_LGBM", "ByFam_Unscaled_LGBM", "ByFam_Scaled_XGB", "ByFam_Scaled_LGBM_4Y", "Global_Direct_LGBM", "ByFam_Direct_LGBM"]
    gbdt_v11b = ["ByFam_Scaled_LGBM", "ByFam_Unscaled_LGBM", "Global_Direct_LGBM", "ByFam_Direct_LGBM"]

    candidates = [
        ("v9 baseline (6, 1-seed)", V9_BRANCHES),
        ("v11 baseline (10, 1-seed)", V9_BRANCHES + ["ByFam_Scaled_XGB", "ByFam_Scaled_LGBM_4Y", "Global_Direct_LGBM", "ByFam_Direct_LGBM"]),
        ("v12a: MS-Neural only (4)", ms_neural),
        ("v12b: MS-Neural + Adaptive (5)", ms_neural + ["Neural_Factor_Adaptive"]),
        ("v12c: MS-Neural + v9 GBDT (6)", ms_neural + gbdt_v9),
        ("v12d: MS-Neural + Adaptive + v9 GBDT (7)", ms_neural + ["Neural_Factor_Adaptive"] + gbdt_v9),
        ("v12e: MS-Neural + v11b GBDT (8)", ms_neural + gbdt_v11b),
        ("v12f: MS-Neural + Adaptive + v11b GBDT (9)", ms_neural + ["Neural_Factor_Adaptive"] + gbdt_v11b),
        ("v12g: MS-Neural + v11 GBDT (10)", ms_neural + gbdt_v11),
        ("v12h: MS-Neural + Adaptive + v11 GBDT (11)", ms_neural + ["Neural_Factor_Adaptive"] + gbdt_v11),
    ]

    print("\n================ ĐỐI CHIẾU OOS V12 (VAL2 & TEST) ================")
    rows = []
    for label, bset in candidates:
        s2, _, _, _ = fit_and_eval_subset(
            bset, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], l2=args.l2
        )
        st, _, wg, _ = fit_and_eval_subset(
            bset,
            [all_preds["val1"], all_preds["val2"]],
            [all_dfs["val1"], all_dfs["val2"]],
            all_preds["test"],
            all_dfs["test"],
            l2=args.l2,
        )
        mean_s = 0.5 * (s2 + st)
        rows.append((mean_s, st, label, bset, s2, wg))
        print(f"  {label:44s} | OOS VAL2={s2:.5f} | OOS TEST={st:.5f} | Mean={mean_s:.5f}", flush=True)

    best_mean, best_te, best_label, best_branches, best_v2, best_wg = min(rows, key=lambda x: x[0])
    print(f"\n>>> WINNER V12: {best_label} | Mean OOS={best_mean:.5f} (VAL2={best_v2:.5f}, TEST={best_te:.5f})")
    print(f">>> Weights (test OOF): {dict(zip(best_branches, np.round(best_wg, 4)))}")

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.")
        return

    kag_spec = cutoffs[3]
    include_ad = "Neural_Factor_Adaptive" in best_branches
    all_preds["kag"] = load_all_branches_for_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        cache_v9=args.cache_v9,
        cache_v10=args.cache_v10,
        cache_v11=args.cache_v11,
        cache_v12=args.cache_v12,
        threads=args.threads,
        force=args.force,
        include_adaptive=include_ad,
    )
    all_dfs["kag"] = kag_spec["future_df"]

    _, pred_kag, wg_kag, _ = fit_and_eval_subset(
        best_branches,
        [all_preds["val1"], all_preds["val2"], all_preds["test"]],
        [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
        all_preds["kag"],
        all_dfs["kag"],
        l2=args.l2,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({"id": all_dfs["kag"]["id"].to_numpy(), "sales": pred_kag})
    assert len(sub_df) == len(all_dfs["kag"]) and int(sub_df["sales"].isna().sum()) == 0
    sub_df.to_csv(args.out, index=False)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"Trọng số cuối (kag): {dict(zip(best_branches, np.round(wg_kag, 4)))}")
    print(f"Đã lưu submission: {args.out} ({len(sub_df):,} rows, mean={sub_df['sales'].mean():.2f})")
    print(f"Tổng thời gian chạy: {elapsed_min:.2f} phút")

    summary = {
        "winner": best_label,
        "branches": best_branches,
        "val2_oos_rmsle": round(float(best_v2), 5),
        "test_oos_rmsle": round(float(best_te), 5),
        "mean_oos_rmsle": round(float(best_mean), 5),
        "global_weights": {k: round(float(v), 5) for k, v in zip(best_branches, wg_kag)},
        "elapsed_minutes": round(elapsed_min, 2),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Sprint cải tiến v10: mở rộng đa dạng mô hình trên nền v9 (`submissions/cache_v9`).

Tái sử dụng 6 nhánh đã cache của v9 và bổ sung 4 nhánh mới:
7.  `Neural_Direct`       (`src/neural_models.py`, mạng Direct neo đa thang thời gian)
8.  `ByFam_Scaled_XGB`    (`src/models.py`, XGBoost By-Family + MinMax theo chuỗi)
9.  `ByFam_CatBoost`      (`src/models.py`, CatBoost By-Family đối xứng)
10. `ByFam_Scaled_LGBM_4Y`(`src/models.py`, LightGBM Scaled trên toàn bộ 2013-2017)

Đánh giá chặt chẽ OOS trên `val2` (fit trên `val1`) và `test` (fit trên `val1+val2`),
in bảng đối chiếu từng nhánh bổ sung so với v9, và chỉ tạo file nộp `kag` khi hoàn tất.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.features import build_sktime_panel
from src.metrics import rmsle
from src.models import (
    align_predictions_to_split,
    make_by_family_catboost_forecaster,
    make_by_family_scaled_lgbm_forecaster,
    make_by_family_scaled_xgb_forecaster,
)
from src.neural_models import (
    align_panel_predictions,
    build_neural_panel,
    predict_neural_direct,
    predict_store_open_probability,
)
from train_v9 import BRANCH_NAMES as V9_BRANCHES
from train_v9 import _expand_store_prob, _run_or_load_npy, build_cutoffs

V10_NEW_BRANCHES = [
    "Neural_Direct",
    "ByFam_Scaled_XGB",
    "ByFam_CatBoost",
    "ByFam_Scaled_LGBM_4Y",
]
ALL_BRANCHES = V9_BRANCHES + V10_NEW_BRANCHES


def run_v10_cutoff(
    spec: dict,
    data_dir: Path,
    cache_v9: Path,
    cache_v10: Path,
    threads: int,
    force: bool,
    branches_to_run: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Nạp 6 nhánh v9 từ cache và train/nạp các nhánh mới v10 được chọn cho 1 cutoff."""
    tag = spec["tag"]
    tr_df = spec["train_df"]
    fu_df = spec["future_df"]
    preds_log: dict[str, np.ndarray] = {}
    target_new = set(branches_to_run if branches_to_run is not None else V10_NEW_BRANCHES)

    for b in V9_BRANCHES:
        cpath = cache_v9 / f"{tag}_{b}.npy"
        if not cpath.exists():
            raise FileNotFoundError(f"Thiếu cache v9: {cpath}. Hãy chạy train_v9.py trước.")
        preds_log[b] = np.load(cpath)

    print(f"\n==================== V10 CUTOFF [{tag.upper()}] ====================", flush=True)

    # 1. Nhánh Neural_Direct mới (tái dùng p_open cache của v9 nếu có)
    if "Neural_Direct" in target_new:
        c_nd = cache_v10 / f"{tag}_Neural_Direct.npy"
        if force or not c_nd.exists():
            t0 = time.perf_counter()
            npanel, _ = build_neural_panel(tr_df, fu_df, repair_promo=True)
            p_open_path = cache_v9 / f"{tag}_p_open.npy"
            p_open_aligned, _ = _run_or_load_npy(
                p_open_path,
                False,
                lambda: align_panel_predictions(
                    _expand_store_prob(predict_store_open_probability(npanel, threads=threads), npanel.n_families),
                    npanel,
                    fu_df,
                ),
            )
            p_open_aligned = np.clip(p_open_aligned, 0.0, 1.0)

            def _compute_nd():
                raw_sales = align_panel_predictions(predict_neural_direct(npanel, data_dir, threads=threads), npanel, fu_df)
                return np.log1p(raw_sales) * p_open_aligned

            preds_log["Neural_Direct"], _ = _run_or_load_npy(c_nd, force, _compute_nd)
            msg = f"  [{'Neural_Direct':22s}] {time.perf_counter() - t0:6.1f}s"
            del npanel
            gc.collect()
        else:
            preds_log["Neural_Direct"] = np.load(c_nd)
            msg = f"  [{'Neural_Direct':22s}]   cache"
        if "sales" in fu_df.columns:
            msg += f" | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds_log['Neural_Direct'])):.5f}"
        print(msg, flush=True)

    # 2. Nhánh GBDT 2Y mới: ByFam_Scaled_XGB & ByFam_CatBoost
    gbdt_2y = [
        (b, fn)
        for b, fn in [
            ("ByFam_Scaled_XGB", make_by_family_scaled_xgb_forecaster),
            ("ByFam_CatBoost", make_by_family_catboost_forecaster),
        ]
        if b in target_new
    ]
    if gbdt_2y:
        if any(force or not (cache_v10 / f"{tag}_{b}.npy").exists() for b, _ in gbdt_2y):
            panel_2y = build_sktime_panel(tr_df, fu_df, start_date="2015-06-01", data_dir=data_dir)
            for bname, factory in gbdt_2y:
                t0 = time.perf_counter()
                cpath = cache_v10 / f"{tag}_{bname}.npy"

                def _fit_2y(mk=factory):
                    fc = mk()
                    fc.fit(y=panel_2y["y_train"], X=panel_2y["X_train"])
                    y_pred = fc.predict(fh=panel_2y["fh"], X=panel_2y["X_future"])
                    aligned = align_predictions_to_split(y_pred, fu_df)
                    return np.log1p(aligned["sales"].to_numpy(dtype=np.float64))

                preds_log[bname], cached = _run_or_load_npy(cpath, force, _fit_2y)
                src_tag = "cache" if cached else f"{time.perf_counter() - t0:6.1f}s"
                msg = f"  [{bname:22s}] {src_tag:>7s}"
                if "sales" in fu_df.columns:
                    msg += f" | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds_log[bname])):.5f}"
                print(msg, flush=True)
            del panel_2y
            gc.collect()
        else:
            for bname, _ in gbdt_2y:
                preds_log[bname] = np.load(cache_v10 / f"{tag}_{bname}.npy")
                if "sales" in fu_df.columns:
                    sc = rmsle(fu_df['sales'].to_numpy(), np.expm1(preds_log[bname]))
                    print(f"  [{bname:22s}]   cache | RMSLE={sc:.5f}", flush=True)

    # 3. Nhánh 4Y: ByFam_Scaled_LGBM_4Y (2013-01-01 -> cutoff)
    if "ByFam_Scaled_LGBM_4Y" in target_new:
        c_4y = cache_v10 / f"{tag}_ByFam_Scaled_LGBM_4Y.npy"
        if force or not c_4y.exists():
            t0 = time.perf_counter()
            panel_4y = build_sktime_panel(tr_df, fu_df, start_date="2013-01-01", data_dir=data_dir)

            def _fit_4y():
                fc = make_by_family_scaled_lgbm_forecaster(random_state=202)
                fc.fit(y=panel_4y["y_train"], X=panel_4y["X_train"])
                y_pred = fc.predict(fh=panel_4y["fh"], X=panel_4y["X_future"])
                aligned = align_predictions_to_split(y_pred, fu_df)
                return np.log1p(aligned["sales"].to_numpy(dtype=np.float64))

            preds_log["ByFam_Scaled_LGBM_4Y"], _ = _run_or_load_npy(c_4y, force, _fit_4y)
            msg = f"  [{'ByFam_Scaled_LGBM_4Y':22s}] {time.perf_counter() - t0:6.1f}s"
            del panel_4y
            gc.collect()
        else:
            preds_log["ByFam_Scaled_LGBM_4Y"] = np.load(c_4y)
            msg = f"  [{'ByFam_Scaled_LGBM_4Y':22s}]   cache"
        if "sales" in fu_df.columns:
            msg += f" | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds_log['ByFam_Scaled_LGBM_4Y'])):.5f}"
        print(msg, flush=True)

    return preds_log


def _opt_simplex(M: np.ndarray, y_log: np.ndarray, prior: np.ndarray, l2: float) -> np.ndarray:
    bounds = [(0.0, 1.0)] * M.shape[0]
    res = minimize(
        lambda w: np.sqrt(np.mean((w @ M - y_log) ** 2)) + l2 * np.sum((w - prior) ** 2),
        x0=prior.copy(),
        bounds=bounds,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
    return w / w.sum()


def fit_and_eval_subset(
    branches: list[str],
    oof_preds: list[dict[str, np.ndarray]],
    oof_dfs: list[pd.DataFrame],
    eval_preds: dict[str, np.ndarray],
    eval_df: pd.DataFrame,
    l2: float = 0.005,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    M_tr = np.hstack([np.vstack([p[b] for b in branches]) for p in oof_preds])
    y_tr = np.concatenate([np.log1p(df["sales"].to_numpy(dtype=np.float64)) for df in oof_dfs])
    fam_tr = np.concatenate([df["family"].astype(str).to_numpy() for df in oof_dfs])

    u = np.full(len(branches), 1.0 / len(branches), dtype=np.float64)
    w_global = _opt_simplex(M_tr, y_tr, u, l2=0.001)
    fam_weights = {
        fam: _opt_simplex(M_tr[:, fam_tr == fam], y_tr[fam_tr == fam], w_global, l2=l2)
        for fam in sorted(np.unique(fam_tr))
    }

    M_ev = np.vstack([eval_preds[b] for b in branches])
    fams = eval_df["family"].astype(str).to_numpy()
    out_log = np.zeros(len(eval_df), dtype=np.float64)
    for fam in np.unique(fams):
        m = fams == fam
        out_log[m] = fam_weights.get(fam, w_global) @ M_ev[:, m]
    pred_sales = np.clip(np.expm1(out_log), 0.0, None)
    score = rmsle(eval_df["sales"].to_numpy(), pred_sales) if "sales" in eval_df.columns else float("nan")
    return score, pred_sales, w_global, fam_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint v10: cải tiến trên nền v9.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-v9", type=Path, default=Path("submissions/cache_v9"))
    parser.add_argument("--cache-v10", type=Path, default=Path("submissions/cache_v10"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v10_hybrid.csv"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--l2", type=float, default=0.005)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Chỉ chạy val1, val2, test để đo OOS trước.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    cutoffs = build_cutoffs(args.data_dir)

    all_preds: dict[str, dict[str, np.ndarray]] = {}
    all_dfs: dict[str, pd.DataFrame] = {}
    for spec in cutoffs[:3]:
        tag = spec["tag"]
        all_preds[tag] = run_v10_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            cache_v9=args.cache_v9,
            cache_v10=args.cache_v10,
            threads=args.threads,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    print("\n================ ĐỐI CHIẾU OOS (VAL2 & TEST) ================")
    candidate_sets = [
        ("v9 baseline (6)", V9_BRANCHES),
        *[(f"v9 + {b}", V9_BRANCHES + [b]) for b in V10_NEW_BRANCHES],
        ("v10 all (10)", ALL_BRANCHES),
    ]
    results = []
    for label, bset in candidate_sets:
        s_val2, _, _, _ = fit_and_eval_subset(
            bset, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], l2=args.l2
        )
        s_test, _, wg_t, _ = fit_and_eval_subset(
            bset,
            [all_preds["val1"], all_preds["val2"]],
            [all_dfs["val1"], all_dfs["val2"]],
            all_preds["test"],
            all_dfs["test"],
            l2=args.l2,
        )
        mean_oos = 0.5 * (s_val2 + s_test)
        results.append((mean_oos, label, bset, s_val2, s_test))
        print(f"  {label:28s} | OOS VAL2={s_val2:.5f} | OOS TEST={s_test:.5f} | Mean={mean_oos:.5f}")

    # Chọn tổ hợp các nhánh cải thiện OOS nếu có (hoặc toàn bộ 10 nhánh nếu tốt nhất)
    best_mean, best_label, best_branches, best_val2, best_test = min(results, key=lambda x: x[0])
    beneficial = [b for b in V10_NEW_BRANCHES if any(r[1] == f"v9 + {b}" and r[0] < results[0][0] for r in results)]
    if beneficial and len(beneficial) < len(V10_NEW_BRANCHES):
        ben_branches = V9_BRANCHES + beneficial
        s2_b, _, _, _ = fit_and_eval_subset(
            ben_branches, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], l2=args.l2
        )
        st_b, _, _, _ = fit_and_eval_subset(
            ben_branches,
            [all_preds["val1"], all_preds["val2"]],
            [all_dfs["val1"], all_dfs["val2"]],
            all_preds["test"],
            all_dfs["test"],
            l2=args.l2,
        )
        mean_b = 0.5 * (s2_b + st_b)
        print(f"  {'v10 beneficial subset':28s} | OOS VAL2={s2_b:.5f} | OOS TEST={st_b:.5f} | Mean={mean_b:.5f} ({beneficial})")
        if mean_b < best_mean:
            best_mean, best_label, best_branches, best_val2, best_test = (
                mean_b,
                "v10 beneficial subset",
                ben_branches,
                s2_b,
                st_b,
            )

    print(f"\n>>> WINNER: {best_label} | Mean OOS={best_mean:.5f} (VAL2={best_val2:.5f}, TEST={best_test:.5f})")

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.")
        return

    kag_spec = cutoffs[3]
    winner_new = [b for b in best_branches if b in V10_NEW_BRANCHES]
    all_preds["kag"] = run_v10_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        cache_v9=args.cache_v9,
        cache_v10=args.cache_v10,
        threads=args.threads,
        force=args.force,
        branches_to_run=winner_new,
    )
    all_dfs["kag"] = kag_spec["future_df"]

    _, pred_kag, wg_kag, wf_kag = fit_and_eval_subset(
        best_branches,
        [all_preds["val1"], all_preds["val2"], all_preds["test"]],
        [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
        all_preds["kag"],
        all_dfs["kag"],
        l2=args.l2,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({"id": all_dfs["kag"]["id"].to_numpy(), "sales": pred_kag})
    sub_df.to_csv(args.out, index=False)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"Trọng số toàn cục cuối ({best_label}): {dict(zip(best_branches, np.round(wg_kag, 4)))}")
    print(f"Đã lưu submission: {args.out} ({len(sub_df):,} rows, mean={sub_df['sales'].mean():.2f})")
    print(f"Tổng thời gian chạy: {elapsed_min:.2f} phút")

    summary = {
        "winner": best_label,
        "branches": best_branches,
        "val2_oos_rmsle": round(best_val2, 5),
        "test_oos_rmsle": round(best_test, 5),
        "mean_oos_rmsle": round(best_mean, 5),
        "global_weights": {k: round(float(v), 5) for k, v in zip(best_branches, wg_kag)},
        "elapsed_minutes": round(elapsed_min, 2),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

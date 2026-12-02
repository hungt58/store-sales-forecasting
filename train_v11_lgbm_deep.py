"""Thử nghiệm v11: Kết hợp 4 nhánh Neural (v9) + làm sâu các nhánh LightGBM (v6/v8 style).

Tái sử dụng cache của v9 (`submissions/cache_v9`) và v10 (`submissions/cache_v10`),
bổ sung các nhánh LightGBM đa góc nhìn:
1. `ByFam_Unscaled_LGBM_4Y`    : Unscaled By-Family LGBM trên toàn bộ 2013-2017
2. `ByFam_Direct_LGBM`         : Multi-Horizon Direct By-Family LGBM (3 chặng 1..4, 5..10, 11..16)
3. `ByFam_Scaled_Direct_LGBM`  : Per-series MinMax Scaled + Multi-Horizon Direct By-Family LGBM
4. `ByFam_ShortLag_Scaled_LGBM`: Scaled By-Family LGBM độ trễ ngắn (1..7 + YoY 364)
5. `ByFam_Recent2017_LGBM`     : Unscaled By-Family LGBM chỉ train trên giai đoạn gần nhất (>= 2017-01-01)
6. `Global_Direct_LGBM`        : Global Multi-Horizon Direct LGBM học chung toàn bộ 33 ngành

Đánh giá OOS chặt chẽ trên `val2` (fit trên `val1`) và `test` (fit trên `val1+val2`),
đồng thời thử nghiệm thêm tầng LGBM Meta-Stacker so với blend tuyến tính có điều chuẩn L2.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sktime.forecasting.compose import ForecastingPipeline, TransformedTargetForecaster

from src.features import PanelLog1pScaledTransformer, build_sktime_panel
from src.metrics import rmsle
from src.models import (
    PanelByFamilyForecaster,
    PanelMultiHorizonDirectForecaster,
    _make_datetime_transformer,
    align_predictions_to_split,
    make_by_family_direct_lgbm_forecaster,
    make_by_family_lgbm_forecaster,
    make_by_family_scaled_lgbm_forecaster,
    make_direct_lgbm_forecaster,
)
from train_v9 import BRANCH_NAMES as V9_BRANCHES
from train_v9 import _run_or_load_npy, build_cutoffs
from train_v10 import fit_and_eval_subset

V10_EXTRA = ["ByFam_Scaled_XGB", "ByFam_Scaled_LGBM_4Y"]
V11_NEW_LGBM = [
    "ByFam_Unscaled_LGBM_4Y",
    "ByFam_Direct_LGBM",
    "ByFam_Scaled_Direct_LGBM",
    "ByFam_ShortLag_Scaled_LGBM",
    "ByFam_Recent2017_LGBM",
    "Global_Direct_LGBM",
]


def make_by_family_scaled_direct_lgbm_forecaster(**lgbm_kwargs) -> TransformedTargetForecaster:
    """By-Family Multi-Horizon Direct LGBM kết hợp chuẩn hóa MinMax `[0, 1]` theo chuỗi sau `log1p`."""
    params = {
        "n_estimators": 500,
        "learning_rate": 0.035,
        "num_leaves": 31,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "min_child_samples": 25,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "random_state": 314,
        "n_jobs": -1,
        "verbose": -1,
    }
    params.update(lgbm_kwargs)
    base_fc = PanelMultiHorizonDirectForecaster(
        estimator=LGBMRegressor(**params),
        bands=((1, 4, 4), (5, 10, 10), (11, 16, 16)),
        recency_decay=0.80,
    )
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family_scaled_direct", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p_scaled", PanelLog1pScaledTransformer()), ("pipeline", pipe)])


def _fit_predict_sktime(factory, panel: dict, fu_df: pd.DataFrame) -> np.ndarray:
    fc = factory()
    fc.fit(y=panel["y_train"], X=panel["X_train"])
    y_pred = fc.predict(fh=panel["fh"], X=panel["X_future"])
    aligned = align_predictions_to_split(y_pred, fu_df)
    return np.log1p(aligned["sales"].to_numpy(dtype=np.float64))


def run_v11_cutoff(
    spec: dict,
    data_dir: Path,
    cache_v9: Path,
    cache_v10: Path,
    cache_v11: Path,
    force: bool,
    branches_to_run: list[str] | None = None,
) -> dict[str, np.ndarray]:
    tag = spec["tag"]
    tr_df = spec["train_df"]
    fu_df = spec["future_df"]
    preds_log: dict[str, np.ndarray] = {}
    target_new = set(branches_to_run if branches_to_run is not None else V11_NEW_LGBM)

    for b in V9_BRANCHES:
        preds_log[b] = np.load(cache_v9 / f"{tag}_{b}.npy")
    for b in V10_EXTRA:
        p = cache_v10 / f"{tag}_{b}.npy"
        if p.exists():
            preds_log[b] = np.load(p)

    print(f"\n==================== V11 CUTOFF [{tag.upper()}] ====================", flush=True)

    # Nhóm 1: 2015-06-01 -> cutoff
    specs_2y = [
        ("ByFam_Direct_LGBM", make_by_family_direct_lgbm_forecaster),
        ("ByFam_Scaled_Direct_LGBM", make_by_family_scaled_direct_lgbm_forecaster),
        (
            "ByFam_ShortLag_Scaled_LGBM",
            lambda: make_by_family_scaled_lgbm_forecaster(
                lags=(1, 2, 3, 4, 5, 6, 7),
                use_yearly_lag=True,
                recency_decay=0.65,
                random_state=777,
            ),
        ),
        ("Global_Direct_LGBM", lambda: make_direct_lgbm_forecaster(random_state=512)),
    ]
    todo_2y = [(b, fn) for b, fn in specs_2y if b in target_new]
    if todo_2y:
        need_panel = any(force or not (cache_v11 / f"{tag}_{b}.npy").exists() for b, _ in todo_2y)
        panel_2y = build_sktime_panel(tr_df, fu_df, start_date="2015-06-01", data_dir=data_dir) if need_panel else None
        for bname, factory in todo_2y:
            t0 = time.perf_counter()
            cpath = cache_v11 / f"{tag}_{bname}.npy"
            preds_log[bname], cached = _run_or_load_npy(
                cpath, force, lambda fn=factory: _fit_predict_sktime(fn, panel_2y, fu_df)
            )
            src_tag = "cache" if cached else f"{time.perf_counter() - t0:6.1f}s"
            msg = f"  [{bname:28s}] {src_tag:>7s}"
            if "sales" in fu_df.columns:
                msg += f" | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds_log[bname])):.5f}"
            print(msg, flush=True)
        if panel_2y is not None:
            del panel_2y
            gc.collect()

    # Nhóm 2: 2013-01-01 -> cutoff (4Y Unscaled)
    if "ByFam_Unscaled_LGBM_4Y" in target_new:
        bname = "ByFam_Unscaled_LGBM_4Y"
        cpath = cache_v11 / f"{tag}_{bname}.npy"
        need = force or not cpath.exists()
        t0 = time.perf_counter()
        panel_4y = build_sktime_panel(tr_df, fu_df, start_date="2013-01-01", data_dir=data_dir) if need else None
        preds_log[bname], cached = _run_or_load_npy(
            cpath,
            force,
            lambda: _fit_predict_sktime(lambda: make_by_family_lgbm_forecaster(random_state=202), panel_4y, fu_df),
        )
        src_tag = "cache" if cached else f"{time.perf_counter() - t0:6.1f}s"
        msg = f"  [{bname:28s}] {src_tag:>7s}"
        if "sales" in fu_df.columns:
            msg += f" | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds_log[bname])):.5f}"
        print(msg, flush=True)
        if panel_4y is not None:
            del panel_4y
            gc.collect()

    # Nhóm 3: 2017-01-01 -> cutoff (Recent 2017)
    if "ByFam_Recent2017_LGBM" in target_new:
        bname = "ByFam_Recent2017_LGBM"
        cpath = cache_v11 / f"{tag}_{bname}.npy"
        need = force or not cpath.exists()
        t0 = time.perf_counter()
        panel_rec = build_sktime_panel(tr_df, fu_df, start_date="2017-01-01", data_dir=data_dir) if need else None
        preds_log[bname], cached = _run_or_load_npy(
            cpath,
            force,
            lambda: _fit_predict_sktime(
                lambda: make_by_family_lgbm_forecaster(n_estimators=400, min_child_samples=15, random_state=303),
                panel_rec,
                fu_df,
            ),
        )
        src_tag = "cache" if cached else f"{time.perf_counter() - t0:6.1f}s"
        msg = f"  [{bname:28s}] {src_tag:>7s}"
        if "sales" in fu_df.columns:
            msg += f" | RMSLE={rmsle(fu_df['sales'].to_numpy(), np.expm1(preds_log[bname])):.5f}"
        print(msg, flush=True)
        if panel_rec is not None:
            del panel_rec
            gc.collect()

    return preds_log


def eval_lgbm_meta_stacker(
    branches: list[str],
    oof_preds: list[dict[str, np.ndarray]],
    oof_dfs: list[pd.DataFrame],
    eval_preds: dict[str, np.ndarray],
    eval_df: pd.DataFrame,
) -> float:
    """Thử nghiệm tầng LGBMRegressor meta-stacker học phi tuyến từ dự báo các nhánh + lịch/promo."""
    def _build_meta_X(preds: dict[str, np.ndarray], df: pd.DataFrame) -> pd.DataFrame:
        dt = pd.to_datetime(df["date"])
        M = np.column_stack([preds[b] for b in branches])
        data = {f"pred_{i}": M[:, i] for i in range(len(branches))}
        data["pred_mean"] = M.mean(axis=1)
        data["pred_std"] = M.std(axis=1)
        data["store_nbr"] = df["store_nbr"].to_numpy(dtype=np.int32)
        data["family_code"] = pd.Categorical(df["family"].astype(str)).codes.astype(np.int32)
        data["dow"] = dt.dt.dayofweek.to_numpy(dtype=np.int32)
        data["dom"] = dt.dt.day.to_numpy(dtype=np.int32)
        data["onpromotion"] = np.log1p(df["onpromotion"].to_numpy(dtype=np.float32))
        return pd.DataFrame(data)

    X_tr = pd.concat([_build_meta_X(p, df) for p, df in zip(oof_preds, oof_dfs)], ignore_index=True)
    y_tr = np.concatenate([np.log1p(df["sales"].to_numpy(dtype=np.float64)) for df in oof_dfs])
    X_ev = _build_meta_X(eval_preds, eval_df)

    # Dùng residual trên trung bình simplex/mean để tránh ngoại suy sai
    reg = LGBMRegressor(
        n_estimators=180,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=60,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    reg.fit(X_tr, y_tr, categorical_feature=["store_nbr", "family_code", "dow"])
    pred_sales = np.clip(np.expm1(reg.predict(X_ev)), 0.0, None)
    return rmsle(eval_df["sales"].to_numpy(), pred_sales)


def main() -> None:
    parser = argparse.ArgumentParser(description="Thử nghiệm v11: Neural (v9) + Deep LightGBM (v6 style).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-v9", type=Path, default=Path("submissions/cache_v9"))
    parser.add_argument("--cache-v10", type=Path, default=Path("submissions/cache_v10"))
    parser.add_argument("--cache-v11", type=Path, default=Path("submissions/cache_v11"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v11_lgbm_deep.csv"))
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
        all_preds[tag] = run_v11_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            cache_v9=args.cache_v9,
            cache_v10=args.cache_v10,
            cache_v11=args.cache_v11,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    def _eval_pair(bset: list[str]) -> tuple[float, float, float, np.ndarray]:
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
        return 0.5 * (s2 + st), s2, st, wg

    v10_winner = V9_BRANCHES + V10_EXTRA
    neural_only = ["Neural_Hurdle", "Neural_HurdleMatched", "Neural_Factor", "Neural_Graph"]
    lgbm_only = ["ByFam_Scaled_LGBM", "ByFam_Unscaled_LGBM", "ByFam_Scaled_LGBM_4Y", *V11_NEW_LGBM]

    print("\n================ ĐỐI CHIẾU OOS (VAL2 & TEST) ================")
    candidates = [
        ("Neural only (4)", neural_only),
        ("LGBM deep only (9)", lgbm_only),
        ("v9 baseline (6)", V9_BRANCHES),
        ("v10 winner (8)", v10_winner),
        *[(f"v9 + {b}", V9_BRANCHES + [b]) for b in V11_NEW_LGBM],
        *[(f"v10 + {b}", v10_winner + [b]) for b in V11_NEW_LGBM],
        ("v9 + all LGBM (12)", V9_BRANCHES + V11_NEW_LGBM),
        ("v10 + all LGBM (14)", v10_winner + V11_NEW_LGBM),
    ]

    rows = []
    for label, bset in candidates:
        mean_s, s2, st, wg = _eval_pair(bset)
        rows.append((mean_s, label, bset, s2, st, wg))
        print(f"  {label:32s} | OOS VAL2={s2:.5f} | OOS TEST={st:.5f} | Mean={mean_s:.5f}", flush=True)

    # Greedy forward selection trên nền v9 và v10 để tìm tập nhánh GBDT tối ưu thật sự
    for base_name, base_list in [("greedy_from_v9", V9_BRANCHES), ("greedy_from_v10", v10_winner)]:
        cur = list(base_list)
        cur_mean, cur_v2, cur_te, cur_wg = _eval_pair(cur)
        pool = list(V11_NEW_LGBM)
        while pool:
            best_cand = None
            for b in pool:
                m, v2, te, wg = _eval_pair(cur + [b])
                if m < cur_mean - 1e-6 and (best_cand is None or m < best_cand[0]):
                    best_cand = (m, b, v2, te, wg)
            if best_cand is None:
                break
            cur_mean, chosen, cur_v2, cur_te, cur_wg = best_cand
            cur.append(chosen)
            pool.remove(chosen)
        rows.append((cur_mean, base_name, cur, cur_v2, cur_te, cur_wg))
        print(f"  {base_name:32s} | OOS VAL2={cur_v2:.5f} | OOS TEST={cur_te:.5f} | Mean={cur_mean:.5f} | added={cur[len(base_list):]}")

    # Kiểm tra thêm LGBM Meta-Stacker trên tập thắng tốt nhất
    best_mean, best_label, best_branches, best_v2, best_te, best_wg = min(rows, key=lambda x: x[0])
    s2_meta = eval_lgbm_meta_stacker(best_branches, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"])
    st_meta = eval_lgbm_meta_stacker(
        best_branches,
        [all_preds["val1"], all_preds["val2"]],
        [all_dfs["val1"], all_dfs["val2"]],
        all_preds["test"],
        all_dfs["test"],
    )
    print(f"  {'LGBM Meta-Stacker (best set)':32s} | OOS VAL2={s2_meta:.5f} | OOS TEST={st_meta:.5f} | Mean={0.5*(s2_meta+st_meta):.5f}")

    print(f"\n>>> BEST LINEAR OOS: {best_label} | Mean={best_mean:.5f} (VAL2={best_v2:.5f}, TEST={best_te:.5f})")
    print(f">>> Weights (test OOF): {dict(zip(best_branches, np.round(best_wg, 4)))}")

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.")
        return

    kag_spec = cutoffs[3]
    winner_new = [b for b in best_branches if b in V11_NEW_LGBM]
    all_preds["kag"] = run_v11_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        cache_v9=args.cache_v9,
        cache_v10=args.cache_v10,
        cache_v11=args.cache_v11,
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
    print(f"Trọng số cuối (kag): {dict(zip(best_branches, np.round(wg_kag, 4)))}")
    print(f"Đã lưu submission: {args.out} ({len(sub_df):,} rows, mean={sub_df['sales'].mean():.2f})")
    summary = {
        "winner": best_label,
        "branches": best_branches,
        "val2_oos_rmsle": round(best_v2, 5),
        "test_oos_rmsle": round(best_te, 5),
        "mean_oos_rmsle": round(best_mean, 5),
        "meta_stacker_val2": round(s2_meta, 5),
        "meta_stacker_test": round(st_meta, 5),
        "global_weights": {k: round(float(v), 5) for k, v in zip(best_branches, wg_kag)},
        "elapsed_minutes": round(elapsed_min, 2),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

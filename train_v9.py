"""Tái lập pipeline huấn luyện v9 Local Hybrid Neural + GBDT trên CPU local.

Kết hợp 6 nhánh mô hình + xác suất mở cửa hàng (`p_open`):
1. `Neural_Hurdle`         (`src/neural_models.py`, matched=False)
2. `Neural_HurdleMatched`  (`src/neural_models.py`, matched=True)
3. `Neural_Factor`         (`src/neural_models.py`, spline trend knots)
4. `Neural_Graph`          (`src/neural_models.py`, cross-store attention)
5. `ByFam_Scaled_LGBM`     (`src/models.py`, MinMax theo từng chuỗi sau log1p)
6. `ByFam_Unscaled_LGBM`   (`src/models.py`, log1p chuẩn theo 33 ngành hàng)

Chạy trên 4 cutoff 16 ngày (`val1`, `val2`, `test`, `kag`), lưu cache từng nhánh để
có thể chạy tiếp nếu ngắt giữa chừng, và tối ưu trọng số blend theo từng `family`
với điều chuẩn L2 (`l2=0.005`) trên các cutoff OOF.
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
    make_by_family_lgbm_forecaster,
    make_by_family_scaled_lgbm_forecaster,
)
from src.neural_models import (
    align_panel_predictions,
    build_neural_panel,
    predict_neural_factor,
    predict_neural_graph,
    predict_neural_hurdle,
    predict_store_open_probability,
)

BRANCH_NAMES = [
    "Neural_Hurdle",
    "Neural_HurdleMatched",
    "Neural_Factor",
    "Neural_Graph",
    "ByFam_Scaled_LGBM",
    "ByFam_Unscaled_LGBM",
]


def build_cutoffs(data_dir: Path) -> list[dict]:
    """Xây dựng 4 cửa sổ 16 ngày liên tiếp: `val1`, `val2`, `test`, `kag`."""
    raw = pd.read_csv(
        data_dir / "train.csv",
        usecols=["id", "date", "store_nbr", "family", "sales", "onpromotion"],
        dtype={"id": "int64", "store_nbr": "int16", "sales": "float32", "onpromotion": "int32"},
    )
    raw = raw.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)

    val1_df = raw[(raw["date"] >= "2017-06-29") & (raw["date"] <= "2017-07-14")].reset_index(drop=True)
    val2_path = data_dir / "validate_split.csv"
    test_path = data_dir / "test_split.csv"
    val2_df = (
        pd.read_csv(val2_path)
        if val2_path.exists()
        else raw[(raw["date"] >= "2017-07-15") & (raw["date"] <= "2017-07-30")].reset_index(drop=True)
    )
    test_df = (
        pd.read_csv(test_path)
        if test_path.exists()
        else raw[(raw["date"] >= "2017-07-31") & (raw["date"] <= "2017-08-15")].reset_index(drop=True)
    )
    kag_df = pd.read_csv(data_dir / "test.csv")

    return [
        {"tag": "val1", "train_df": raw[raw["date"] < "2017-06-29"].reset_index(drop=True), "future_df": val1_df},
        {"tag": "val2", "train_df": raw[raw["date"] < "2017-07-15"].reset_index(drop=True), "future_df": val2_df},
        {"tag": "test", "train_df": raw[raw["date"] < "2017-07-31"].reset_index(drop=True), "future_df": test_df},
        {"tag": "kag", "train_df": raw, "future_df": kag_df},
    ]


def _run_or_load_npy(cache_path: Path, force: bool, fn) -> tuple[np.ndarray, bool]:
    if cache_path.exists() and not force:
        return np.load(cache_path), True
    arr = fn()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr, False


def _expand_store_prob(p_open: np.ndarray, n_families: int) -> np.ndarray:
    """Mở rộng xác suất mở cửa `(horizon, n_stores)` thành `(horizon, n_stores * n_families)`."""
    return np.repeat(p_open[:, :, None], n_families, axis=2).reshape(p_open.shape[0], -1)


def run_cutoff(
    spec: dict,
    data_dir: Path,
    cache_dir: Path,
    threads: int,
    gbdt_start_date: str,
    force: bool,
) -> dict[str, np.ndarray]:
    """Train hoặc nạp cache dự báo `log1p(sales)` cho toàn bộ 6 nhánh tại 1 cutoff."""
    tag = spec["tag"]
    tr_df = spec["train_df"]
    fu_df = spec["future_df"]
    preds_log: dict[str, np.ndarray] = {}

    print(f"\n==================== CUTOFF [{tag.upper()}] ====================", flush=True)
    print(
        f"Train: {tr_df['date'].min()} -> {tr_df['date'].max()} ({len(tr_df):,} rows) | "
        f"Future: {fu_df['date'].min()} -> {fu_df['date'].max()} ({len(fu_df):,} rows)",
        flush=True,
    )

    neural_branches = ["Neural_Hurdle", "Neural_HurdleMatched", "Neural_Factor", "Neural_Graph"]
    if any(force or not (cache_dir / f"{tag}_{b}.npy").exists() for b in neural_branches):
        npanel, repaired = build_neural_panel(tr_df, fu_df, repair_promo=True)
        print(
            f"  [NeuralPanel] cutoff={npanel.cutoff}, horizon={npanel.horizon}, promo_repairs={len(repaired)}",
            flush=True,
        )

        p_open_aligned, from_cache = _run_or_load_npy(
            cache_dir / f"{tag}_p_open.npy",
            force,
            lambda: align_panel_predictions(
                _expand_store_prob(predict_store_open_probability(npanel, threads=threads), npanel.n_families),
                npanel,
                fu_df,
            ),
        )
        p_open_aligned = np.clip(p_open_aligned, 0.0, 1.0)
        if not from_cache:
            print(f"  [StoreOpenProb] mean={p_open_aligned.mean():.4f}", flush=True)

        neural_specs = [
            ("Neural_Hurdle", lambda: predict_neural_hurdle(npanel, data_dir, matched=False, threads=threads)),
            ("Neural_HurdleMatched", lambda: predict_neural_hurdle(npanel, data_dir, matched=True, threads=threads)),
            ("Neural_Factor", lambda: predict_neural_factor(npanel, data_dir, threads=threads)),
            ("Neural_Graph", lambda: predict_neural_graph(npanel, data_dir, threads=threads)),
        ]
        for bname, fn in neural_specs:
            t0 = time.perf_counter()

            def _compute(model_fn=fn):
                raw_sales = align_panel_predictions(model_fn(), npanel, fu_df)
                return np.log1p(raw_sales) * p_open_aligned

            preds_log[bname], cached = _run_or_load_npy(cache_dir / f"{tag}_{bname}.npy", force, _compute)
            src_tag = "cache" if cached else f"{time.perf_counter() - t0:6.1f}s"
            msg = f"  [{bname:22s}] {src_tag:>7s}"
            if "sales" in fu_df.columns:
                sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds_log[bname]))
                msg += f" | RMSLE={sc:.5f}"
            print(msg, flush=True)

        del npanel
        gc.collect()
    else:
        for bname in neural_branches:
            preds_log[bname] = np.load(cache_dir / f"{tag}_{bname}.npy")
            if "sales" in fu_df.columns:
                sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds_log[bname]))
                print(f"  [{bname:22s}]   cache | RMSLE={sc:.5f}", flush=True)

    gbdt_branches = ["ByFam_Scaled_LGBM", "ByFam_Unscaled_LGBM"]
    if any(force or not (cache_dir / f"{tag}_{b}.npy").exists() for b in gbdt_branches):
        panel = build_sktime_panel(
            train_df=tr_df,
            future_df=fu_df,
            start_date=gbdt_start_date,
            data_dir=data_dir,
        )
        gbdt_specs = [
            ("ByFam_Scaled_LGBM", make_by_family_scaled_lgbm_forecaster),
            ("ByFam_Unscaled_LGBM", make_by_family_lgbm_forecaster),
        ]
        for bname, factory in gbdt_specs:
            t0 = time.perf_counter()

            def _fit_predict(mk=factory):
                fc = mk()
                fc.fit(y=panel["y_train"], X=panel["X_train"])
                y_pred = fc.predict(fh=panel["fh"], X=panel["X_future"])
                aligned = align_predictions_to_split(y_pred, fu_df)
                return np.log1p(aligned["sales"].to_numpy(dtype=np.float64))

            preds_log[bname], cached = _run_or_load_npy(cache_dir / f"{tag}_{bname}.npy", force, _fit_predict)
            src_tag = "cache" if cached else f"{time.perf_counter() - t0:6.1f}s"
            msg = f"  [{bname:22s}] {src_tag:>7s}"
            if "sales" in fu_df.columns:
                sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds_log[bname]))
                msg += f" | RMSLE={sc:.5f}"
            print(msg, flush=True)

        del panel
        gc.collect()
    else:
        for bname in gbdt_branches:
            preds_log[bname] = np.load(cache_dir / f"{tag}_{bname}.npy")
            if "sales" in fu_df.columns:
                sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds_log[bname]))
                print(f"  [{bname:22s}]   cache | RMSLE={sc:.5f}", flush=True)

    return preds_log


def _opt_simplex(M: np.ndarray, y_log: np.ndarray, prior: np.ndarray, l2: float) -> np.ndarray:
    """Tối ưu trọng số trên simplex `w >= 0, sum(w) == 1` với L2 hướng về `prior`."""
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


def fit_per_family_weights(
    oof_preds: list[dict[str, np.ndarray]],
    oof_dfs: list[pd.DataFrame],
    l2: float = 0.005,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Tối ưu trọng số chung toàn cục và trọng số riêng 33 ngành hàng điều chuẩn L2."""
    M_all = np.hstack([np.vstack([p[b] for b in BRANCH_NAMES]) for p in oof_preds])
    y_all = np.concatenate([np.log1p(df["sales"].to_numpy(dtype=np.float64)) for df in oof_dfs])
    fam_all = np.concatenate([df["family"].astype(str).to_numpy() for df in oof_dfs])

    uniform = np.full(len(BRANCH_NAMES), 1.0 / len(BRANCH_NAMES), dtype=np.float64)
    w_global = _opt_simplex(M_all, y_all, uniform, l2=0.001)

    fam_weights: dict[str, np.ndarray] = {}
    for fam in sorted(np.unique(fam_all)):
        mask = fam_all == fam
        fam_weights[fam] = _opt_simplex(M_all[:, mask], y_all[mask], w_global, l2=l2)
    return w_global, fam_weights


def apply_per_family_blend(
    preds: dict[str, np.ndarray],
    future_df: pd.DataFrame,
    w_global: np.ndarray,
    fam_weights: dict[str, np.ndarray],
) -> np.ndarray:
    """Áp dụng trọng số theo từng `family` trên không gian `log1p` rồi trả về `sales`."""
    M = np.vstack([preds[b] for b in BRANCH_NAMES])
    fams = future_df["family"].astype(str).to_numpy()
    out_log = np.zeros(len(future_df), dtype=np.float64)
    for fam in np.unique(fams):
        mask = fams == fam
        w = fam_weights.get(fam, w_global)
        out_log[mask] = w @ M[:, mask]
    return np.clip(np.expm1(out_log), 0.0, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pipeline v9 Local Hybrid Neural + GBDT.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("submissions/cache_v9"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v9_reproduced.csv"))
    parser.add_argument("--threads", type=int, default=4, help="Số luồng CPU cho các nhánh PyTorch (mặc định: 4).")
    parser.add_argument("--gbdt-start-date", type=str, default="2015-06-01")
    parser.add_argument("--l2", type=float, default=0.005)
    parser.add_argument("--force", action="store_true", help="Train lại toàn bộ kể cả khi đã có cache.")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra dữ liệu và các cutoff, không train.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    cutoffs = build_cutoffs(args.data_dir)
    if args.dry_run:
        for c in cutoffs:
            print(
                f"[DRY-RUN] {c['tag']:4s} | train: {c['train_df']['date'].min()} -> {c['train_df']['date'].max()} "
                f"({len(c['train_df']):,}) | future: {c['future_df']['date'].min()} -> {c['future_df']['date'].max()} "
                f"({len(c['future_df']):,})"
            )
        return

    all_preds: dict[str, dict[str, np.ndarray]] = {}
    all_dfs: dict[str, pd.DataFrame] = {}
    for spec in cutoffs:
        tag = spec["tag"]
        all_preds[tag] = run_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            threads=args.threads,
            gbdt_start_date=args.gbdt_start_date,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    # 1. Đánh giá OOF chặt chẽ (không dùng tương lai để fit trọng số):
    w_g_val2, w_f_val2 = fit_per_family_weights([all_preds["val1"]], [all_dfs["val1"]], l2=args.l2)
    pred_val2_oos = apply_per_family_blend(all_preds["val2"], all_dfs["val2"], w_g_val2, w_f_val2)
    val2_oos_rmsle = rmsle(all_dfs["val2"]["sales"].to_numpy(), pred_val2_oos)

    w_g_test, w_f_test = fit_per_family_weights(
        [all_preds["val1"], all_preds["val2"]],
        [all_dfs["val1"], all_dfs["val2"]],
        l2=args.l2,
    )
    pred_test_oos = apply_per_family_blend(all_preds["test"], all_dfs["test"], w_g_test, w_f_test)
    test_oos_rmsle = rmsle(all_dfs["test"]["sales"].to_numpy(), pred_test_oos)

    # 2. Fit trọng số cuối trên cả 3 cutoff OOF (val1, val2, test) để dự báo Kaggle:
    w_g_kag, w_f_kag = fit_per_family_weights(
        [all_preds["val1"], all_preds["val2"], all_preds["test"]],
        [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
        l2=args.l2,
    )
    val2_oof_rmsle = rmsle(
        all_dfs["val2"]["sales"].to_numpy(),
        apply_per_family_blend(all_preds["val2"], all_dfs["val2"], w_g_kag, w_f_kag),
    )
    pred_kag = apply_per_family_blend(all_preds["kag"], all_dfs["kag"], w_g_kag, w_f_kag)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({"id": all_dfs["kag"]["id"].to_numpy(), "sales": pred_kag})
    assert len(sub_df) == len(all_dfs["kag"]), "Row count mismatch!"
    assert int(sub_df["sales"].isna().sum()) == 0, "NaN detected in predictions!"
    sub_df.to_csv(args.out, index=False)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print("\n================ TỔNG KẾT PIPELINE V9 ================")
    print(f"OOS VAL2 RMSLE (fit trên val1)           : {val2_oos_rmsle:.5f}")
    print(f"OOF VAL2 RMSLE (fit trên val1+val2+test) : {val2_oof_rmsle:.5f}")
    print(f"OOS TEST RMSLE (fit trên val1+val2)      : {test_oos_rmsle:.5f}")
    print(f"Trọng số toàn cục cuối (kag)             : {dict(zip(BRANCH_NAMES, np.round(w_g_kag, 4)))}")
    print(f"Submission đã lưu                        : {args.out} ({len(sub_df):,} rows, mean={sub_df['sales'].mean():.2f})")
    print(f"Tổng thời gian chạy                      : {elapsed_min:.2f} phút")

    summary = {
        "val2_oos_rmsle": round(val2_oos_rmsle, 5),
        "val2_oof_rmsle": round(val2_oof_rmsle, 5),
        "oos_test_rmsle": round(test_oos_rmsle, 5),
        "global_weights": {k: round(float(v), 5) for k, v in zip(BRANCH_NAMES, w_g_kag)},
        "family_weights": {
            fam: {k: round(float(v), 5) for k, v in zip(BRANCH_NAMES, w)}
            for fam, w in w_f_kag.items()
        },
        "elapsed_minutes": round(elapsed_min, 2),
    }
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

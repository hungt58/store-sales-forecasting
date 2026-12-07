"""Sprint v17: Nâng cấp Clean-EQ (lọc Động đất 04/2016) + Learned SchedulePredictor + EMA cho 4 nhánh Neural chủ lực.

Bối cảnh từ `v16` (`0.36669`):
- Trong `v16`, 15/17 nhánh (chiếm ~88.6% trọng số) chưa được hưởng bộ sửa promo học máy `SchedulePredictor`
  (giảm 24% lỗi tái tạo lịch promo ngày `2017-08-16`: `0.36201 -> 0.27462`), và các nhánh Neural gốc
  (`Hurdle`, `HurdleMatched`, `StoreDecomp`, `TxOilCrossFam`) chưa lọc nhiễu Động đất `2016-04-16..2016-05-15`.

`v17` nâng cấp đồng bộ 4 nhánh Neural trụ cột (mỗi nhánh 3 seeds + EQ Mask + SchedulePredictor + EMA):
1. `Neural_HurdleClean_MS3`        (lọc EQ + SchedulePredictor + EMA)
2. `Neural_HurdleMatchedClean_MS3` (lọc EQ + SchedulePredictor + EMA)
3. `Neural_StoreDecompClean_MS3`   (lọc EQ + SchedulePredictor + EMA)
4. `Neural_TxOilCrossFamClean_MS3` (lọc EQ + SchedulePredictor + `tx/oil` + exact YoY + EMA)

Chạy song song `4 workers × 4 threads = 16 threads` (~22–25 phút cho đủ 4 cutoff),
đối chiếu OOS chặt chẽ cả hai phương án (thay thế nhánh cũ vs gộp bổ sung) + kiểm tra mức điều chuẩn `L2`
trên `VAL2` và `TEST` trước khi xuất file nộp `kag`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.metrics import rmsle
from src.neural_models import (
    NeuralPanelData,
    _HurdleNet,
    _RetailHurdleHistory,
    align_panel_predictions,
    build_neural_panel,
)
from train_v9 import build_cutoffs
from train_v13_breakthrough import (
    _CrossFamilyHurdleNet,
    _StateAwareHurdleHistory,
    _StoreDecompNet,
    fit_eval_robust,
)
from train_v14_seq_txoil import _TxOilStateHurdleHistory
from train_v15_fast_breakthrough import _earthquake_mask
from train_v16_multiscale_hf_sched import (
    V15_BASE_BRANCHES,
    repair_panel_with_schedule_predictor,
)

V16_BASE_BRANCHES = V15_BASE_BRANCHES + ["Neural_HFV2_Long_MS3", "Neural_HFV2_TxHuber_MS3"]

CLEAN_SEEDS = {
    "HurdleClean": [7111, 8111, 9111],
    "HurdleMatchedClean": [7211, 8211, 9211],
    "StoreDecompClean": [7311, 8311, 9311],
    "TxOilCrossFamClean": [7411, 8411, 9411],
}


def _apply_eq_mask_to_history(hist, panel: NeuralPanelData) -> None:
    """Loại các ngày Động đất `2016-04-16..2016-05-15` khỏi `opened` & `valid` khi lấy mẫu huấn luyện."""
    eq = _earthquake_mask(panel.dates[: panel.cutoff])
    hist.opened[eq] = False
    hist.valid[eq] = False


def _ema_update(net: nn.Module, ema_state: dict[str, torch.Tensor] | None, decay: float = 0.992) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        if ema_state is None:
            return {k: v.detach().clone() for k, v in net.state_dict().items()}
        for k, v in net.state_dict().items():
            if v.is_floating_point():
                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_state[k].copy_(v)
    return ema_state


def predict_hurdle_clean(
    panel: NeuralPanelData,
    data_dir: Path,
    matched: bool,
    seed: int,
    threads: int = 4,
    steps: int = 3900,
    samples: int = 92000,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _RetailHurdleHistory(panel, data_dir, matched=matched)
    _apply_eq_mask_to_history(hist, panel)
    x, cal, ids, tgt, valid = hist.sampled_training(rng, samples)
    batch_test = hist.test_features()
    net = _HurdleNet(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.005)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    ema_start = int(steps * 0.80)
    ema_state = None
    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv = x[row], tgt[row], valid[row]
        inc = (yy > 0).float()
        occ, pos, traffic = net(xx, cal[row], ids[row])
        pred = torch.sigmoid(occ) * pos
        traffic_y = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        sale_loss = ((pos - yy).square() * inc).sum() / inc.sum().clamp_min(1)
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.12 * (traffic - traffic_y).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sch.step()
        if step >= ema_start:
            ema_state = _ema_update(net, ema_state)

    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(batch_test[0]), 96):
            occ, pos, _ = net(*(v[i : i + 96] for v in batch_test))
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


def predict_store_decomp_clean(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int,
    threads: int = 4,
    steps: int = 3900,
    samples: int = 92000,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _StateAwareHurdleHistory(panel, data_dir)
    _apply_eq_mask_to_history(hist, panel)
    x, cal, ids, tgt, valid = hist.sampled_training(rng, samples)
    batch_test = hist.test_features()
    net = _StoreDecompNet(hist, x.shape[-1], cal.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    ema_start = int(steps * 0.80)
    ema_state = None
    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv = x[row], tgt[row], valid[row]
        inc = (yy > 0).float()
        occ, pos, st_mean = net(xx, cal[row], ids[row])
        pred = torch.sigmoid(occ) * pos
        true_st = (yy * vv).sum(dim=1) / vv.sum(dim=1).clamp_min(1)
        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        sale_loss = ((pos - yy).square() * inc).sum() / inc.sum().clamp_min(1)
        macro_loss = (st_mean - true_st).square().mean()
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.25 * macro_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sch.step()
        if step >= ema_start:
            ema_state = _ema_update(net, ema_state)

    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(batch_test[0]), 96):
            occ, pos, _ = net(*(v[i : i + 96] for v in batch_test))
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


def predict_txoil_crossfam_clean(
    panel: NeuralPanelData,
    data_dir: Path,
    seed: int,
    threads: int = 4,
    steps: int = 4000,
    samples: int = 92000,
) -> np.ndarray:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = _TxOilStateHurdleHistory(panel, data_dir)
    _apply_eq_mask_to_history(hist, panel)
    x, cal, ids, tgt, valid = hist.sampled_training(rng, samples)
    batch_test = hist.test_features()
    net = _CrossFamilyHurdleNet(hist, x.shape[-1], cal.shape[-1], d_model=64)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)

    ema_start = int(steps * 0.80)
    ema_state = None
    for step in range(steps):
        row = torch.randint(len(x), (80,))
        xx, yy, vv = x[row], tgt[row], valid[row]
        inc = (yy > 0).float()
        occ, pos, traffic = net(xx, cal[row], ids[row])
        pred = torch.sigmoid(occ) * pos
        traffic_y = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
        fit_loss = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        occ_loss = (F.binary_cross_entropy_with_logits(occ, inc, reduction="none") * vv).sum() / vv.sum().clamp_min(1)
        sale_loss = ((pos - yy).square() * inc).sum() / inc.sum().clamp_min(1)
        loss = fit_loss + 0.22 * occ_loss + 0.14 * sale_loss + 0.12 * (traffic - traffic_y).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sch.step()
        if step >= ema_start:
            ema_state = _ema_update(net, ema_state)

    if ema_state is not None:
        net.load_state_dict(ema_state)
    net.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(batch_test[0]), 96):
            occ, pos, _ = net(*(v[i : i + 96] for v in batch_test))
            preds.append(torch.sigmoid(occ) * pos)
    return torch.expm1(torch.cat(preds).clamp(0.0, 18.0)).numpy().reshape(panel.horizon, -1)


def _v17_worker(
    kind: str,
    seed: int,
    npanel: NeuralPanelData,
    data_dir: Path,
    fu_df: pd.DataFrame,
    p_open: np.ndarray,
    cp: Path,
    threads: int,
) -> tuple[str, int, float, float]:
    t0 = time.perf_counter()
    if kind == "HurdleClean":
        raw = predict_hurdle_clean(npanel, data_dir, matched=False, seed=seed, threads=threads)
    elif kind == "HurdleMatchedClean":
        raw = predict_hurdle_clean(npanel, data_dir, matched=True, seed=seed, threads=threads)
    elif kind == "StoreDecompClean":
        raw = predict_store_decomp_clean(npanel, data_dir, seed=seed, threads=threads)
    else:
        raw = predict_txoil_crossfam_clean(npanel, data_dir, seed=seed, threads=threads)
    arr = np.log1p(align_panel_predictions(raw, npanel, fu_df)) * p_open
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, arr)
    dt = time.perf_counter() - t0
    sc = rmsle(fu_df["sales"].to_numpy(), np.expm1(arr)) if "sales" in fu_df.columns else float("nan")
    return kind, seed, dt, sc


def run_v17_cutoff(
    spec: dict,
    data_dir: Path,
    caches: dict[str, Path],
    threads: int,
    workers: int,
    force: bool,
    kinds_to_run: list[str] | None = None,
) -> dict[str, np.ndarray]:
    tag = spec["tag"]
    tr_df = spec["train_df"]
    fu_df = spec["future_df"]
    c9, c10, c11, c12, c13, c14, c15, c16, c17 = (caches[f"v{i}"] for i in range(9, 18))
    p_open = np.clip(np.load(c9 / f"{tag}_p_open.npy"), 0.0, 1.0)
    preds: dict[str, np.ndarray] = {}

    # Nạp 17 nhánh v16 từ cache
    for b, sds in [
        ("Neural_Hurdle", [1411, 2411]),
        ("Neural_HurdleMatched", [1411, 2411]),
        ("Neural_Factor", [1161, 2161]),
        ("Neural_Graph", [1721]),
    ]:
        preds[f"{b}_MS{len(sds)+1}"] = np.mean(
            [np.load(c9 / f"{tag}_{b}.npy")] + [np.load(c12 / f"{tag}_{b}_s{sd}.npy") for sd in sds], axis=0
        )
    preds["ByFam_Unscaled_LGBM"] = np.load(c9 / f"{tag}_ByFam_Unscaled_LGBM.npy")
    preds["ByFam_Scaled_XGB"] = np.load(c10 / f"{tag}_ByFam_Scaled_XGB.npy")
    preds["ByFam_Scaled_LGBM_4Y"] = np.load(c10 / f"{tag}_ByFam_Scaled_LGBM_4Y.npy")
    preds["Global_Direct_LGBM"] = np.load(c11 / f"{tag}_Global_Direct_LGBM.npy")
    preds["ByFam_Direct_LGBM"] = np.load(c11 / f"{tag}_ByFam_Direct_LGBM.npy")
    preds["Neural_CrossFamilyHurdle_MS3"] = np.mean(
        [np.load(c13 / f"{tag}_Neural_CrossFamilyHurdle_s{sd}.npy") for sd in [311, 1311, 2311]], axis=0
    )
    preds["Neural_StoreDecomp_MS3"] = np.mean(
        [np.load(c13 / f"{tag}_Neural_StoreDecomp_s{sd}.npy") for sd in [611, 1611, 2611]], axis=0
    )
    preds["ByFam_Direct_Hurdle_LGBM"] = np.load(c13 / f"{tag}_ByFam_Direct_Hurdle_LGBM.npy")
    preds["Neural_Seq2Horizon_MS3"] = np.mean(
        [np.load(c14 / f"{tag}_Neural_Seq2Horizon_s{sd}.npy") for sd in [911, 1911, 2911]], axis=0
    )
    preds["Neural_TxOilCrossFam_MS3"] = np.mean(
        [np.load(c14 / f"{tag}_Neural_TxOilCrossFam_s{sd}.npy") for sd in [421, 1421, 2421]], axis=0
    )
    preds["Neural_HurdleFactor_MS3"] = np.mean(
        [np.load(c15 / f"{tag}_Neural_HurdleFactor_s{sd}.npy") for sd in [1611, 2611, 3611]], axis=0
    )
    preds["Neural_HFV2_Long_MS3"] = np.mean(
        [np.load(c16 / f"{tag}_Neural_HFV2_Long_s{sd}.npy") for sd in [4111, 5111, 6111]], axis=0
    )
    preds["Neural_HFV2_TxHuber_MS3"] = np.mean(
        [np.load(c16 / f"{tag}_Neural_HFV2_TxHuber_s{sd}.npy") for sd in [4311, 5311, 6311]], axis=0
    )

    target_kinds = kinds_to_run if kinds_to_run is not None else list(CLEAN_SEEDS.keys())
    print(f"\n==================== V17 CUTOFF [{tag.upper()}] ====================", flush=True)

    jobs = []
    for kind in target_kinds:
        for sd in CLEAN_SEEDS[kind]:
            cp = c17 / f"{tag}_Neural_{kind}_s{sd}.npy"
            if force or not cp.exists():
                jobs.append((kind, sd, cp))

    if jobs:
        npanel_raw, _ = build_neural_panel(tr_df, fu_df, repair_promo=False)
        npanel, recs = repair_panel_with_schedule_predictor(npanel_raw)
        if recs:
            print(f"  [SchedulePredictor] Đã sửa: {recs}", flush=True)
        n_workers = max(1, min(workers, len(jobs)))
        print(f"  [Parallel] Chạy {len(jobs)} seed bằng {n_workers} workers x {threads} threads...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_v17_worker, k, sd, npanel, data_dir, fu_df, p_open, cp, threads) for k, sd, cp in jobs]
            for fut in as_completed(futs):
                k, sd, dt, sc = fut.result()
                msg = f"  [{k:20s} s={sd:4d}] {dt:6.1f}s"
                if np.isfinite(sc):
                    msg += f" | RMSLE={sc:.5f}"
                print(msg, flush=True)
        del npanel, npanel_raw
        gc.collect()

    old_map = {
        "HurdleClean": "Neural_Hurdle_MS3",
        "HurdleMatchedClean": "Neural_HurdleMatched_MS3",
        "StoreDecompClean": "Neural_StoreDecomp_MS3",
        "TxOilCrossFamClean": "Neural_TxOilCrossFam_MS3",
    }
    for kind in target_kinds:
        bname = f"Neural_{kind}_MS3"
        preds[bname] = np.mean([np.load(c17 / f"{tag}_Neural_{kind}_s{sd}.npy") for sd in CLEAN_SEEDS[kind]], axis=0)
        if "sales" in fu_df.columns:
            sc_new = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds[bname]))
            sc_old = rmsle(fu_df["sales"].to_numpy(), np.expm1(preds[old_map[kind]]))
            print(f"  => {bname:30s} | old={sc_old:.5f} -> clean={sc_new:.5f} ({sc_new - sc_old:+.5f})", flush=True)

    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint v17: Clean-EQ + SchedulePredictor + EMA cho 4 nhánh Neural chủ lực.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("submissions/submission_v17_clean_eq_sched.csv"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    caches = {f"v{i}": Path(f"submissions/cache_v{i}") for i in range(9, 18)}
    t_start = time.perf_counter()
    cutoffs = build_cutoffs(args.data_dir)
    all_preds: dict[str, dict[str, np.ndarray]] = {}
    all_dfs: dict[str, pd.DataFrame] = {}

    for spec in cutoffs[:3]:
        tag = spec["tag"]
        all_preds[tag] = run_v17_cutoff(
            spec=spec,
            data_dir=args.data_dir,
            caches=caches,
            threads=args.threads,
            workers=args.workers,
            force=args.force,
        )
        all_dfs[tag] = spec["future_df"]

    new_branches = [f"Neural_{k}_MS3" for k in CLEAN_SEEDS]
    replaced_v16 = [
        {
            "Neural_Hurdle_MS3": "Neural_HurdleClean_MS3",
            "Neural_HurdleMatched_MS3": "Neural_HurdleMatchedClean_MS3",
            "Neural_StoreDecomp_MS3": "Neural_StoreDecompClean_MS3",
            "Neural_TxOilCrossFam_MS3": "Neural_TxOilCrossFamClean_MS3",
        }.get(b, b)
        for b in V16_BASE_BRANCHES
    ]

    # Tạo thêm 6-seed pooled version (3 seed cũ + 3 seed Clean-EQ) cho các nhánh trùng kiến trúc để kiểm tra
    for tag in ("val1", "val2", "test"):
        all_preds[tag]["Neural_Hurdle_MS6"] = 0.5 * all_preds[tag]["Neural_Hurdle_MS3"] + 0.5 * all_preds[tag]["Neural_HurdleClean_MS3"]
        all_preds[tag]["Neural_HurdleMatched_MS6"] = (
            0.5 * all_preds[tag]["Neural_HurdleMatched_MS3"] + 0.5 * all_preds[tag]["Neural_HurdleMatchedClean_MS3"]
        )
        all_preds[tag]["Neural_StoreDecomp_MS6"] = (
            0.5 * all_preds[tag]["Neural_StoreDecomp_MS3"] + 0.5 * all_preds[tag]["Neural_StoreDecompClean_MS3"]
        )
        all_preds[tag]["Neural_TxOilCrossFam_MS6"] = (
            0.5 * all_preds[tag]["Neural_TxOilCrossFam_MS3"] + 0.5 * all_preds[tag]["Neural_TxOilCrossFamClean_MS3"]
        )

    pooled_v16 = [
        {
            "Neural_Hurdle_MS3": "Neural_Hurdle_MS6",
            "Neural_HurdleMatched_MS3": "Neural_HurdleMatched_MS6",
            "Neural_StoreDecomp_MS3": "Neural_StoreDecomp_MS6",
            "Neural_TxOilCrossFam_MS3": "Neural_TxOilCrossFam_MS6",
        }.get(b, b)
        for b in V16_BASE_BRANCHES
    ]

    candidates = [
        ("v16 baseline (17, l2=0.03)", V16_BASE_BRANCHES, 0.03),
        ("v17a: Replace 4 -> Clean-EQ (17, l2=0.03)", replaced_v16, 0.03),
        ("v17b: Replace 4 -> Clean-EQ (17, l2=0.02)", replaced_v16, 0.02),
        ("v17c: Pooled 6-seed (17, l2=0.03)", pooled_v16, 0.03),
        ("v17d: Pooled 6-seed (17, l2=0.02)", pooled_v16, 0.02),
        ("v17e: Append all 4 Clean (21, l2=0.03)", V16_BASE_BRANCHES + new_branches, 0.03),
        ("v17f: Append all 4 Clean (21, l2=0.02)", V16_BASE_BRANCHES + new_branches, 0.02),
    ]

    print("\n================ ĐỐI CHIẾU OOS V17 (VAL2 & TEST) ================")
    rows = []
    for label, bset, l2v in candidates:
        s2, _, _, _ = fit_eval_robust(
            bset, [all_preds["val1"]], [all_dfs["val1"]], all_preds["val2"], all_dfs["val2"], l2_g=l2v, l2_f=l2v
        )
        st, _, wg, _ = fit_eval_robust(
            bset,
            [all_preds["val1"], all_preds["val2"]],
            [all_dfs["val1"], all_dfs["val2"]],
            all_preds["test"],
            all_dfs["test"],
            l2_g=l2v,
            l2_f=l2v,
        )
        m = 0.5 * (s2 + st)
        rows.append((m, st, label, bset, l2v, s2, wg))
        print(f"  {label:44s} | OOS VAL2={s2:.5f} | OOS TEST={st:.5f} | Mean={m:.5f}", flush=True)

    best_mean, best_te, best_label, best_branches, best_l2, best_v2, _ = min(rows, key=lambda x: x[0])
    print(f"\n>>> WINNER V17: {best_label} | Mean OOS={best_mean:.5f} (VAL2={best_v2:.5f}, TEST={best_te:.5f})")

    if args.eval_only:
        print(f"Hoàn tất eval-only sau {(time.perf_counter() - t_start)/60:.2f} phút.")
        return

    kag_spec = cutoffs[3]
    all_preds["kag"] = run_v17_cutoff(
        spec=kag_spec,
        data_dir=args.data_dir,
        caches=caches,
        threads=args.threads,
        workers=args.workers,
        force=args.force,
    )
    all_dfs["kag"] = kag_spec["future_df"]
    # Trên KAG, với bản Pooled 6-seed, ưu tiên 70% bản Clean (đã dùng SchedulePredictor cho 2017-08-16) + 30% bản cũ!
    all_preds["kag"]["Neural_Hurdle_MS6"] = (
        0.3 * all_preds["kag"]["Neural_Hurdle_MS3"] + 0.7 * all_preds["kag"]["Neural_HurdleClean_MS3"]
    )
    all_preds["kag"]["Neural_HurdleMatched_MS6"] = (
        0.3 * all_preds["kag"]["Neural_HurdleMatched_MS3"] + 0.7 * all_preds["kag"]["Neural_HurdleMatchedClean_MS3"]
    )
    all_preds["kag"]["Neural_StoreDecomp_MS6"] = (
        0.3 * all_preds["kag"]["Neural_StoreDecomp_MS3"] + 0.7 * all_preds["kag"]["Neural_StoreDecompClean_MS3"]
    )
    all_preds["kag"]["Neural_TxOilCrossFam_MS6"] = (
        0.3 * all_preds["kag"]["Neural_TxOilCrossFam_MS3"] + 0.7 * all_preds["kag"]["Neural_TxOilCrossFamClean_MS3"]
    )

    _, pred_kag, wg_kag, wf_kag = fit_eval_robust(
        best_branches,
        [all_preds["val1"], all_preds["val2"], all_preds["test"]],
        [all_dfs["val1"], all_dfs["val2"], all_dfs["test"]],
        all_preds["kag"],
        all_dfs["kag"],
        l2_g=best_l2,
        l2_f=best_l2,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.DataFrame({"id": all_dfs["kag"]["id"].to_numpy(), "sales": pred_kag})
    assert len(sub_df) == len(all_dfs["kag"]) and int(sub_df["sales"].isna().sum()) == 0
    sub_df.to_csv(args.out, index=False)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"Trọng số toàn cục cuối (32 ngành): {dict(zip(best_branches, np.round(wg_kag, 4)))}")
    print(f"Đã lưu submission: {args.out} ({len(sub_df):,} rows, mean={sub_df['sales'].mean():.2f})")
    print(f"Tổng thời gian chạy: {elapsed_min:.2f} phút")

    summary = {
        "winner": best_label,
        "branches": best_branches,
        "l2": best_l2,
        "val2_oos_rmsle": round(float(best_v2), 5),
        "test_oos_rmsle": round(float(best_te), 5),
        "mean_oos_rmsle": round(float(best_mean), 5),
        "global_weights_excl_school": {k: round(float(v), 5) for k, v in zip(best_branches, wg_kag)},
        "school_weights": {k: round(float(v), 5) for k, v in zip(best_branches, wf_kag["SCHOOL AND OFFICE SUPPLIES"])},
        "elapsed_minutes": round(elapsed_min, 2),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Tạo cache OOS cho một kỳ 16 ngày MỚI (22 nhánh của v18d-H2), chạy tiếp được nếu gián đoạn.

Ví dụ (từ thư mục gốc dự án, nơi có data/, src/, train_v9.py ... train_v18_*.py):
  python run_extra_window.py --tag p16a --cutoff 2016-07-30 --threads 4 --workers 4
Kỳ dự báo = 16 ngày ngay sau cutoff (31/7–15/8/2016). Chỉ dùng lịch sử <= cutoff để huấn luyện.
Kết quả: submissions/cache_p16a/{tag}_M22.npz + {tag}_meta.csv + timing_{tag}.jsonl
Dừng bằng Ctrl+C rồi chạy lại đúng lệnh cũ: mọi nhánh/seed đã có file .npy sẽ được nạp, không train lại.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import train_v9 as T9
import train_v10 as T10
import train_v11_lgbm_deep as T11
import train_v12_neural_boost as T12
import train_v13_breakthrough as T13
import train_v14_seq_txoil as T14
import train_v15_fast_breakthrough as T15
import train_v16_multiscale_hf_sched as T16
import train_v17_clean_eq_sched as T17
import train_v18_full4y_dpgbdt as T18

NEW4 = ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3", "Neural_FactorClean_MS3", "DirectPanel_Hurdle_CatBoost"]
B22 = T18.V17_BASE_BRANCHES + NEW4


def build_spec(data_dir: Path, tag: str, cutoff: str, days: int = 16) -> dict:
    raw = pd.read_csv(
        data_dir / "train.csv",
        usecols=["id", "date", "store_nbr", "family", "sales", "onpromotion"],
        dtype={"id": "int64", "store_nbr": "int16", "sales": "float32", "onpromotion": "int32"},
    )
    raw = raw.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)  # cùng quy ước với val1
    c = pd.Timestamp(cutoff)
    d0 = (c + pd.Timedelta(days=1)).strftime("%Y-%m-%d"); d1 = (c + pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    tr = raw[raw["date"] <= cutoff].reset_index(drop=True)      # build_cutoffs dùng so sánh chuỗi ngày
    fu = raw[(raw["date"] >= d0) & (raw["date"] <= d1)].reset_index(drop=True)
    assert len(fu) == days * 1782, f"kỳ dự báo có {len(fu)} dòng, cần {days * 1782}"
    assert str(tr["date"].max())[:10] == cutoff and str(fu["date"].min())[:10] == d0
    return {"tag": tag, "train_df": tr, "future_df": fu}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--tag", default="p16a")
    ap.add_argument("--cutoff", default="2016-07-30")
    ap.add_argument("--cache-root", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stages", default="9,10,11,12,13,14,15,16,17,18")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    root = a.cache_root or Path(f"submissions/cache_{a.tag}")
    caches = {f"v{i}": root / f"cache_v{i}" for i in range(9, 19)}
    for p in caches.values():
        p.mkdir(parents=True, exist_ok=True)
    spec = build_spec(a.data_dir, a.tag, a.cutoff)
    tag, fu = a.tag, spec["future_df"]
    print(f"[{tag}] train {str(spec['train_df'].date.min())[:10]}→{str(spec['train_df'].date.max())[:10]} "
          f"({(pd.Timestamp(spec['train_df'].date.max()) - pd.Timestamp(spec['train_df'].date.min())).days + 1} ngày; nhánh 4Y dùng toàn bộ vì span=1460 > lịch sử, start=max(0,cutoff-span)) | "
          f"future {str(fu.date.min())[:10]}→{str(fu.date.max())[:10]} ({len(fu)} dòng)", flush=True)

    # Khóa hàng: lưu lần đầu, các lần chạy sau phải khớp tuyệt đối
    keys = fu[["date", "store_nbr", "family"]].copy()
    keys["date"] = keys["date"].astype(str).str[:10]
    kp = root / f"keys_{tag}.csv"
    if kp.exists():
        old = pd.read_csv(kp, dtype={"store_nbr": "int64"})
        assert (old.date.values == keys.date.values).all() and (old.store_nbr.values == keys.store_nbr.values).all() \
            and (old.family.values == keys.family.values).all(), "Khóa (date, store_nbr, family) không khớp cache đã lưu!"
    else:
        keys.to_csv(kp, index=False)
    if a.dry_run:
        print("dry-run OK; B22 =", len(B22)); return

    log = root / f"timing_{tag}.jsonl"
    def timed(name, fn):
        t0 = time.perf_counter(); out = fn(); dt = time.perf_counter() - t0
        with open(log, "a") as f:
            f.write(json.dumps({"stage": name, "seconds": round(dt, 1), "threads": a.threads, "workers": a.workers}) + "\n")
        print(f"### stage {name} xong sau {dt/60:.1f} phút", flush=True); return out

    if a.workers <= 1:
        # ProcessPoolExecutor (fork) có thể treo ở tiến trình con sau khi tiến trình cha đã mở thread pool
        # (đã gặp ở v16 trên máy 2 nhân). Với 1 worker, chạy tuần tự ngay trong tiến trình chính: kết quả như nhau.
        from concurrent.futures import Future

        class _SerialPool:
            def __init__(self, *args, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *exc): return False
            def submit(self, fn, *args, **kw):
                f = Future(); f.set_result(fn(*args, **kw)); return f

        for M in (T14, T15, T16, T17, T18):
            M.ProcessPoolExecutor = _SerialPool
            M.as_completed = lambda fs: list(fs)

    st = set(a.stages.split(","))
    thr, wk, fo, dd = a.threads, a.workers, a.force, a.data_dir
    if "9" in st:
        timed("v9", lambda: T9.run_cutoff(spec, dd, caches["v9"], thr, "2015-06-01", fo))
    if "10" in st:
        timed("v10", lambda: T10.run_v10_cutoff(spec, dd, caches["v9"], caches["v10"], thr, fo,
                                                 branches_to_run=["ByFam_Scaled_XGB", "ByFam_Scaled_LGBM_4Y"]))
    if "11" in st:
        timed("v11", lambda: T11.run_v11_cutoff(spec, dd, caches["v9"], caches["v10"], caches["v11"], fo,
                                                 branches_to_run=["ByFam_Direct_LGBM", "Global_Direct_LGBM"]))
    if "12" in st:
        timed("v12", lambda: T12.load_all_branches_for_cutoff(spec, dd, caches["v9"], caches["v10"], caches["v11"],
                                                               caches["v12"], thr, fo, include_adaptive=False))
    if "13" in st:
        timed("v13", lambda: T13.run_v13_cutoff(spec, dd, caches["v9"], caches["v10"], caches["v11"], caches["v12"],
                                                 caches["v13"], thr, wk, fo,
                                                 new_branches_to_run=["Neural_CrossFamilyHurdle_MS3", "Neural_StoreDecomp_MS3", "ByFam_Direct_Hurdle_LGBM"]))
    if "14" in st:
        timed("v14", lambda: T14.run_v14_cutoff(spec, dd, caches["v9"], caches["v10"], caches["v11"], caches["v12"],
                                                 caches["v13"], caches["v14"], thr, wk, fo,
                                                 new_branches_to_run=["Neural_Seq2Horizon_MS3", "Neural_TxOilCrossFam_MS3"]))
    if "15" in st:
        timed("v15", lambda: T15.run_v15_cutoff(spec, dd, caches["v9"], caches["v10"], caches["v11"], caches["v12"],
                                                 caches["v13"], caches["v14"], caches["v15"], thr, wk, fo,
                                                 new_branches_to_run=["Neural_HurdleFactor_MS3"]))
    if "16" in st:
        timed("v16", lambda: T16.run_v16_cutoff(spec, dd, caches, thr, wk, fo,
                                                 new_branches_to_run=["Neural_HFV2_Long_MS3", "Neural_HFV2_TxHuber_MS3"]))
    if "17" in st:
        timed("v17", lambda: T17.run_v17_cutoff(spec, dd, caches, thr, wk, fo, kinds_to_run=["StoreDecompClean"]))
    if "18" in st:
        preds = timed("v18", lambda: T18.run_v18_cutoff(spec, dd, caches, thr, wk, fo, target_branches=NEW4))
        M = np.vstack([np.asarray(preds[b], dtype=np.float64) for b in B22])
        assert M.shape == (22, len(fu)) and np.isfinite(M).all()
        np.savez_compressed(root / f"{tag}_M22.npz", **{b: preds[b] for b in B22})
        meta = fu[["date", "store_nbr", "family", "sales", "onpromotion"]].copy()
        meta.to_csv(root / f"{tag}_meta.csv", index=False)
        print(f"[{tag}] đã lưu {root / (tag + '_M22.npz')} ({M.shape})", flush=True)


if __name__ == "__main__":
    main()

"""v12 = v9 + nhánh Neural_AdaptiveCalendar (deep_calendar_adaptive của notebook rouaanaim).

- Tái dùng nguyên 6 nhánh đã cache của v9 (submissions/cache_v9), không train lại.
- Nhánh mới lấy từ optimized/run_fold.py (module gốc trong optimized/ref, không sửa),
  cùng các mốc cắt của v9: val1=2017-06-29, val2=2017-07-15, test=2017-07-31, kag=test.csv.
  Mốc nào chưa có thì tự train (khoảng 30 giây mỗi mốc).
- Giống v9: nhân p_open (cache v9) trong thang log cho nhánh neural, fit trọng số
  theo family (SLSQP, L2 về trọng số chung) và đánh giá OOS: val2 fit trên val1, test fit trên val1+val2.
- So sánh trực tiếp v9 (6 nhánh) với v12 (7 nhánh) trên cùng dữ liệu và cùng cách fit.

Chạy: python train_v12_adaptive.py   (cần numpy, pandas, scipy, torch)
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "optimized"))
V9 = ["Neural_Hurdle", "Neural_HurdleMatched", "Neural_Factor", "Neural_Graph", "ByFam_Scaled_LGBM", "ByFam_Unscaled_LGBM"]
NEW = "Neural_AdaptiveCalendar"
TAGS = {"val1": "2017-06-29", "val2": "2017-07-15", "test": "2017-07-31", "kag": "test"}
CACHE = ROOT / "submissions" / "cache_v9"
FOLDS = ROOT / "artifacts" / "backtests" / "folds"


def rmsle_log(pred_log, y_log):
    return float(np.sqrt(np.mean((pred_log - y_log) ** 2)))


def future_frames():
    raw = pd.read_csv(ROOT / "data" / "train.csv", usecols=["id", "date", "store_nbr", "family", "sales"])
    raw = raw.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    out = {}
    for tag, start in TAGS.items():
        if tag == "kag":
            out[tag] = pd.read_csv(ROOT / "data" / "test.csv")
        else:
            end = (pd.Timestamp(start) + pd.Timedelta(days=15)).strftime("%Y-%m-%d")
            part = raw[(raw.date >= start) & (raw.date <= end)]
            # v9 lấy val1 từ train.csv sắp theo (date, store, family), còn val2/test từ file split giữ thứ tự id
            out[tag] = (part if tag == "val1" else part.sort_values("id")).reset_index(drop=True)
    return out


def align(arr_log, fu):
    """arr_log (16, store, family) theo thứ tự panel -> vector theo thứ tự dòng của fu."""
    d = pd.to_datetime(fu["date"])
    di = (d - d.min()).dt.days.to_numpy()
    stores = np.sort(fu["store_nbr"].unique()); fams = np.sort(fu["family"].astype(str).unique())
    si = np.searchsorted(stores, fu["store_nbr"].to_numpy()); fi = np.searchsorted(fams, fu["family"].astype(str).to_numpy())
    return arr_log[di, si, fi].astype(np.float64)


def adaptive_branch(tag, fu):
    path = FOLDS / TAGS[tag] / "adaptive_calendar.npy"
    if not path.exists():
        import run_fold
        run_fold.main(TAGS[tag], ["adaptive_calendar"])
    return align(np.load(path), fu) * np.clip(np.load(CACHE / f"{tag}_p_open.npy"), 0, 1)


def opt_simplex(M, y, prior, l2):
    res = minimize(lambda w: np.sqrt(np.mean((w @ M - y) ** 2)) + l2 * np.sum((w - prior) ** 2),
                   x0=prior.copy(), bounds=[(0.0, 1.0)] * M.shape[0],
                   constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, method="SLSQP")
    w = np.clip(res.x, 0, 1); return w / w.sum()


def fit(preds, frames, branches, l2=0.005):
    M = np.hstack([np.vstack([p[b] for b in branches]) for p in preds])
    y = np.concatenate([np.log1p(f["sales"].to_numpy(np.float64)) for f in frames])
    fam = np.concatenate([f["family"].astype(str).to_numpy() for f in frames])
    wg = opt_simplex(M, y, np.full(len(branches), 1 / len(branches)), 0.001)
    return wg, {f: opt_simplex(M[:, fam == f], y[fam == f], wg, l2) for f in np.unique(fam)}


def blend(pred, fu, branches, wg, wf):
    M = np.vstack([pred[b] for b in branches]); fams = fu["family"].astype(str).to_numpy()
    out = np.zeros(len(fu))
    for f in np.unique(fams):
        m = fams == f; out[m] = wf.get(f, wg) @ M[:, m]
    return out


def main():
    fr = future_frames()
    P = {}
    for tag, fu in fr.items():
        P[tag] = {b: np.load(CACHE / f"{tag}_{b}.npy").astype(np.float64) for b in V9}
        P[tag][NEW] = adaptive_branch(tag, fu)
        assert all(len(v) == len(fu) for v in P[tag].values())
    y = {t: np.log1p(fr[t]["sales"].to_numpy(np.float64)) for t in ("val1", "val2", "test")}
    report = {}
    print("Nhánh đơn (RMSLE):")
    for t in ("val1", "val2", "test"):
        print(" ", t, {b: round(rmsle_log(P[t][b], y[t]), 5) for b in V9 + [NEW]})
    for name, br in (("v9 (6 nhánh)", V9), ("v12 = v9 + AdaptiveCalendar", V9 + [NEW])):
        wg, wf = fit([P["val1"]], [fr["val1"]], br)
        s2 = rmsle_log(blend(P["val2"], fr["val2"], br, wg, wf), y["val2"])
        wg, wf = fit([P["val1"], P["val2"]], [fr["val1"], fr["val2"]], br)
        st = rmsle_log(blend(P["test"], fr["test"], br, wg, wf), y["test"])
        report[name] = dict(oos_val2=round(s2, 5), oos_test=round(st, 5), mean=round((s2 + st) / 2, 5))
        print(f"{name:30s} OOS val2={s2:.5f}  OOS test={st:.5f}  mean={(s2 + st) / 2:.5f}")
    br = V9 + [NEW]
    wg, wf = fit([P[t] for t in ("val1", "val2", "test")], [fr[t] for t in ("val1", "val2", "test")], br)
    kag = fr["kag"]
    sales = np.clip(np.expm1(blend(P["kag"], kag, br, wg, wf)), 0, None)
    sub = pd.DataFrame({"id": kag["id"].to_numpy(), "sales": sales})
    sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    sub = sub.set_index("id").loc[sample["id"]].reset_index()
    assert len(sub) == 28512 and np.isfinite(sub.sales).all() and (sub.sales >= 0).all()
    out = ROOT / "submissions" / "submission_v12_adaptive.csv"
    sub.to_csv(out, index=False)
    report["global_weights_kag"] = {b: round(float(w), 5) for b, w in zip(br, wg)}
    out.with_suffix(".summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("global weights:", report["global_weights_kag"]); print("saved", out, sub.sales.describe().round(2).to_dict())


if __name__ == "__main__":
    main()

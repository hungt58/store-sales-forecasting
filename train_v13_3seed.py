"""v13 = v9 với 4 nhánh neural lấy trung bình 3 seed.

Mỗi nhánh Neural_{Hurdle, HurdleMatched, Factor, Graph} = trung bình (thang log, đã nhân p_open của v9) của:
  seed 1: cache v9 (submissions/cache_v9, src/neural_models.py)
  seed 2, 3: module gốc rouaanaim (optimized/ref) chạy bằng optimized/run_fold.py,
             lưu ở artifacts/backtests/folds (seed gốc) và folds_s2 (seed +1000).
2 nhánh GBDT giữ nguyên cache v9. Fit trọng số theo family y hệt v9 (l2=0.005).
Mốc cắt: val1=2017-06-29, val2=2017-07-15, test=2017-07-31, kag=test.csv.

Chạy: python train_v13_3seed.py   (cần numpy, pandas, scipy; các file .npy đã có sẵn)
"""
import json
import numpy as np
import pandas as pd
import train_v12_adaptive as T

MAP = {"Neural_Hurdle": "hurdle", "Neural_HurdleMatched": "hurdle_matched",
       "Neural_Factor": "factor", "Neural_Graph": "graph"}
BT = T.ROOT / "artifacts" / "backtests"
OUT = T.ROOT / "submissions" / "submission_v13_3seed.csv"


def branches(tag, fu, three_seed):
    P = {b: np.load(T.CACHE / f"{tag}_{b}.npy").astype(np.float64) for b in T.V9}
    if three_seed:
        p = np.clip(np.load(T.CACHE / f"{tag}_p_open.npy"), 0, 1)
        for b, m in MAP.items():
            extra = [T.align(np.load(BT / sub / T.TAGS[tag] / f"{m}.npy"), fu) * p for sub in ("folds", "folds_s2")]
            P[b] = (P[b] + extra[0] + extra[1]) / 3
    return P


def main():
    fr = T.future_frames()
    y = {t: np.log1p(fr[t]["sales"].to_numpy(np.float64)) for t in ("val1", "val2", "test")}
    report, final = {}, None
    for name, three in (("v9", False), ("v13_3seed", True)):
        P = {t: branches(t, fr[t], three) for t in fr}
        wg, wf = T.fit([P["val1"]], [fr["val1"]], T.V9)
        s2 = T.rmsle_log(T.blend(P["val2"], fr["val2"], T.V9, wg, wf), y["val2"])
        wg, wf = T.fit([P["val1"], P["val2"]], [fr["val1"], fr["val2"]], T.V9)
        st = T.rmsle_log(T.blend(P["test"], fr["test"], T.V9, wg, wf), y["test"])
        report[name] = dict(oos_val2=round(s2, 5), oos_test=round(st, 5), mean=round((s2 + st) / 2, 5))
        print(f"{name:10s} OOS val2={s2:.5f} OOS test={st:.5f} mean={(s2 + st) / 2:.5f}")
        if three:
            wg, wf = T.fit([P[t] for t in ("val1", "val2", "test")], [fr[t] for t in ("val1", "val2", "test")], T.V9)
            final = np.clip(np.expm1(T.blend(P["kag"], fr["kag"], T.V9, wg, wf)), 0, None)
            report["global_weights_kag"] = {b: round(float(w), 5) for b, w in zip(T.V9, wg)}
    sub = pd.DataFrame({"id": fr["kag"]["id"].to_numpy(), "sales": final})
    sample = pd.read_csv(T.ROOT / "data" / "sample_submission.csv")
    sub = sub.set_index("id").loc[sample["id"]].reset_index()
    assert list(sub.columns) == ["id", "sales"] and len(sub) == 28512
    assert np.array_equal(sub["id"].to_numpy(), sample["id"].to_numpy())
    assert np.isfinite(sub["sales"]).all() and (sub["sales"] >= 0).all()
    sub.to_csv(OUT, index=False)
    OUT.with_suffix(".summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    v9 = pd.read_csv(T.ROOT / "submissions" / "submission_v9_reproduced.csv").set_index("id").loc[sample["id"]]
    d = np.log1p(sub["sales"].to_numpy()) - np.log1p(v9["sales"].to_numpy())
    print("saved", OUT, "| khác v9 trên thang log: RMS", round(float(np.sqrt(np.mean(d ** 2))), 4), "mean", round(float(d.mean()), 4))


if __name__ == "__main__":
    main()

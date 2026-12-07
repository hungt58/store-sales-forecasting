"""Chấm mô hình MỨC: (1) RMSE mức 16 ngày theo chuỗi: pb vs mô hình mới; (2) trộn mức: q = pb + 0,6·adjV3(OOF) + λ·(L̂ − TB pb),
λ học LOWO trên 7 kỳ trong; test là holdout; p15b đối chứng.   Chạy: python pp/hier/lvl_eval.py v1"""
import sys, pickle, numpy as np, pandas as pd
tag = sys.argv[1] if len(sys.argv) > 1 else "v1"
fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
INNER = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2"]; ALL = INNER + ["test", "p15b"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
Dd = {}; rows = []
for w in ALL:
    f = fr[w][0].reset_index(drop=True); m = f.clean.values; pb = np.maximum(f.pb.values, 0); y = f.ly.values
    adj = np.load(f"pp/ml/out/cvadj_old7_9w_{w}.npy")
    E = pd.read_pickle(f"pp/hier/out/lvl_{tag}_{w}.pkl")
    lh = f[["store_nbr", "family"]].merge(E, on=["store_nbr", "family"], how="left").lvl_hat.values
    key = [f.store_nbr.values, f.family.values]
    pbar = pd.Series(pb).groupby(key).transform("mean").values; ybar = pd.Series(y).groupby(key).transform("mean").values
    x = np.nan_to_num(lh - pbar)
    u = m & ~pd.DataFrame({"s": key[0], "f": key[1]}).duplicated().values
    rows.append(dict(win=w, lvl_rmse_pb=rm((ybar - pbar)[u]), lvl_rmse_new=rm(np.nan_to_num(ybar - lh)[u]), corr_gap=np.corrcoef(x[u], (ybar - pbar)[u])[0, 1]))
    Dd[w] = dict(y=y[m], pb=pb[m], adj=adj[m], x=x[m])
print(pd.DataFrame(rows).round(5).to_string())
def fit(ws, a):
    X = np.concatenate([Dd[w]["x"] for w in ws]); R = np.concatenate([Dd[w]["y"] - Dd[w]["pb"] - a * Dd[w]["adj"] for w in ws]); return (X @ R) / (X @ X)
def dl(w, lam, a):
    d = Dd[w]; b = d["pb"] + a * d["adj"]; return rm(d["y"] - np.maximum(b + lam * d["x"], 0)) - rm(d["y"] - np.maximum(b, 0))
for a in (0.0, 0.6):
    cv = {w: dl(w, fit([x for x in INNER if x != w], a), a) for w in INNER}; lam = fit(INNER, a)
    print(f"trên {'pb' if a == 0 else 'pb+0,6·adjV3'}: λ={lam:.3f} | CV TB {np.mean(list(cv.values())):+.6f} tốt hơn {sum(v < 0 for v in cv.values())}/7 | "
          f"kỳ gần {np.mean([cv[w] for w in ('p17h1', 'val1', 'val2')]):+.6f} | test {dl('test', lam, a):+.6f} | p15b {dl('p15b', lam, a):+.6f}")
    print("   theo kỳ:", {k: round(v, 6) for k, v in cv.items()})
    for lf in (0.1, 0.2, 0.3):
        print(f"   λ cố định {lf}: CV {np.mean([dl(w, lf, a) for w in INNER]):+.6f} test {dl('test', lf, a):+.6f} p15b {dl('p15b', lf, a):+.6f}")

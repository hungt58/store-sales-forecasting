"""Mức mới (không áp SCHOOL — theo quy ước dự án: SCHOOL xử lý riêng), lưới λ, chồng lên V3 OOF (α 0,6). Chạy: python pp/hier/lvl_eval2.py v2"""
import sys, pickle, numpy as np, pandas as pd
tag = sys.argv[1]; fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
INNER = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2"]; D = {}
for w in INNER + ["test", "p15b"]:
    f = fr[w][0].reset_index(drop=True); m = f.clean.values; pb = np.maximum(f.pb.values, 0); y = f.ly.values
    E = pd.read_pickle(f"pp/hier/out/lvl_{tag}_{w}.pkl"); lh = f[["store_nbr", "family"]].merge(E, on=["store_nbr", "family"], how="left").lvl_hat.values
    pbar = pd.Series(pb).groupby([f.store_nbr.values, f.family.values]).transform("mean").values
    x = np.where((f.family == "SCHOOL AND OFFICE SUPPLIES").values, 0, np.nan_to_num(lh - pbar))
    D[w] = dict(y=y[m], b=pb[m] + 0.6 * np.load(f"pp/ml/out/cvadj_old7_9w_{w}.npy")[m], pb=pb[m], x=x[m])
def dl(w, l, base="b"): d = D[w]; return rm(d["y"] - np.maximum(d[base] + l * d["x"], 0)) - rm(d["y"] - np.maximum(d[base], 0))
for l in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
    cv = [dl(w, l) for w in INNER]
    print(f"λ {l}: CV {np.mean(cv):+.6f} tốt hơn {sum(v<0 for v in cv)}/7 xấu nhất {max(cv):+.6f} | kỳ gần {np.mean(cv[4:]):+.6f} | test {dl('test', l):+.6f} | p15b {dl('p15b', l):+.6f}")
print("trên V3 vs trên pb (λ 0,2): test", round(dl("test", 0.2), 6), round(dl("test", 0.2, "pb"), 6))

"""Chấm mô hình hình dạng độc lập trên nền kiểu Kaggle (p).  x = hình dạng mới − hình dạng của nền.
q = p + α·adjV3(OOF) + λ·x ; λ học LOWO trên 8 kỳ còn lại (mọi kỳ, gồm test); báo riêng nhóm kỳ kiểu Kaggle. Chạy: python pp/hier/shape_eval.py s1"""
import sys, pickle, numpy as np, pandas as pd
tag = sys.argv[1]; fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
W = ["p16c", "p16a", "p16b", "p17h2", "p17h1", "val1", "val2", "test", "p15b"]; KL = ["p16b", "p16c", "p17h1", "p17h2", "p15b"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
D = {}; rows = []
for w in W:
    f = fr[w][0].reset_index(drop=True); m = f.clean.values; y = f.ly.values; key = [f.store_nbr.values, f.family.values]
    base = np.maximum(f.p.values, 0); cen = lambda v: v - pd.Series(v).groupby(key).transform("mean").values
    sb = cen(base); t = cen(y); sn = np.load(f"pp/hier/out/shape_{tag}_{w}.npy"); adj = np.load(f"pp/ml/out/cvadj_old7_9w_{w}.npy")
    rows.append(dict(win=w, shape_rmse_nen=rm((t - sb)[m]), shape_rmse_moi=rm((t - sn)[m]), shape_rmse_nen_V3=rm((t - sb - 0.6 * adj)[m]),
                     corr_x_loi=np.corrcoef((sn - sb)[m], (t - sb)[m])[0, 1], corr_x_adj=np.corrcoef((sn - sb)[m], adj[m])[0, 1]))
    D[w] = dict(y=y[m], b=base[m], adj=adj[m], x=(sn - sb)[m])
print(pd.DataFrame(rows).set_index("win").round(5).to_string())
for a in (0.0, 0.6):
    def fit(ws):
        X = np.concatenate([D[w]["x"] for w in ws]); R = np.concatenate([D[w]["y"] - D[w]["b"] - a * D[w]["adj"] for w in ws]); return X @ R / (X @ X)
    def dl(w, l): d = D[w]; b = d["b"] + a * d["adj"]; return rm(d["y"] - np.maximum(b + l * d["x"], 0)) - rm(d["y"] - np.maximum(b, 0))
    res = {w: (fit([x for x in W if x != w]), ) for w in W}; out = {w: dl(w, res[w][0]) for w in W}
    print(f"\ntrên {'nền' if a == 0 else 'nền + 0,6·V3'}: λ(LOWO) ≈ {np.mean([res[w][0] for w in W]):.3f} | TB 9 kỳ {np.mean(list(out.values())):+.6f} tốt hơn {sum(v < 0 for v in out.values())}/9 | kiểu Kaggle {np.mean([out[w] for w in KL]):+.6f} | test {out['test']:+.6f}")
    print("   ", {k: round(v, 6) for k, v in out.items()})
    for l in (0.1, 0.2, 0.3, 0.5):
        o = {w: dl(w, l) for w in W}; print(f"   λ {l}: TB {np.mean(list(o.values())):+.6f} {sum(v < 0 for v in o.values())}/9 | kiểu Kaggle {np.mean([o[w] for w in KL]):+.6f} | xấu nhất {max(o.values()):+.6f}")

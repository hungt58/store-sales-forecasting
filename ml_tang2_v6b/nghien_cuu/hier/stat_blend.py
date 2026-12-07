"""Sàng lọc rẻ: nhánh thống kê đơn giản (đã có trong frames) có bổ trợ pb không? q = pb + Σβ_k (stat_k − pb), β LOWO."""
import pickle, numpy as np, pandas as pd
z = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
INNER = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
K = ["m7", "m14", "m28", "sdow_mean", "sdow_med", "ly364", "last1"]
D = {}
for w in INNER + ["test", "p15b"]:
    f = z[w][0]; m = f.clean.values; pb = np.maximum(f.pb.values, 0)
    D[w] = dict(y=f.ly.values[m], pb=pb[m], **{k: (np.nan_to_num(f[k].values, nan=pb) - pb)[m] for k in K})
    print(w, {k: round(rm(D[w]["y"] - D[w]["pb"] - D[w][k]), 4) for k in K}, "pb", round(rm(D[w]["y"] - D[w]["pb"]), 4))
def fit(ws, ks):
    X = np.vstack([np.column_stack([D[w][k] for k in ks]) for w in ws]); r = np.concatenate([D[w]["y"] - D[w]["pb"] for w in ws])
    return np.linalg.solve(X.T @ X + 1e-3 * np.eye(len(ks)), X.T @ r)
def dl(w, ks, b): d = D[w]; return rm(d["y"] - np.maximum(d["pb"] + sum(x * d[k] for x, k in zip(b, ks)), 0)) - rm(d["y"] - d["pb"])
for ks in (["sdow_mean"], ["m7"], ["m28"], ["ly364"], ["sdow_mean", "m7", "m28"], K):
    cv = [dl(w, ks, fit([x for x in INNER if x != w], ks)) for w in INNER]; b = fit(INNER, ks)
    print("+".join(ks), np.round(b, 3), "cv", round(np.mean(cv), 6), "worst", round(max(cv), 6), "test", round(dl("test", ks, b), 6), "p15b", round(dl("p15b", ks, b), 6))

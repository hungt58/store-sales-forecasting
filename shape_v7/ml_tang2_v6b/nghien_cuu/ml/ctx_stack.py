"""Stacking theo ngữ cảnh: r = ly − pb ≈ Σ_g D·(w_g),  D = (nhánh − pb) (22 cột),
w = w_chung + w_họ + w_h + w_khuyếnmãi + w_trạngthái + w_mức  (ridge kéo về 0 = blend gốc).
LOWO trên 7 kỳ trong; kỳ test để dành. Chạy: python pp/ml/ctx_stack.py"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "pp/ml"); from core import *
fr_, B = data(); nb = len(B)

def groups(f):
    pb = np.maximum(f.pb.values, 0)
    g = {"all": np.zeros(len(f), int),
         "fam": f.family.astype("category").cat.set_categories(sorted(fr_["kag"][0].family.unique())).cat.codes.values,
         "h": np.digitize(f.h.values, [4.5, 10.5]),
         "promo": (f.onpromotion.values > 0).astype(int) + (np.log1p(f.onpromotion.values) - np.log1p(f.promo28.values) > 0.5),
         "state": np.digitize(f.zero56.values, [0.05, 0.3]),
         "lvl": np.digitize(pb, [1.0, 3.0, 5.0])}
    return g

SIZES = {"all": 1, "fam": 33, "h": 3, "promo": 3, "state": 3, "lvl": 4}

def design(w, use):
    f, M = fr_[w]; pb = np.maximum(f.pb.values, 0); D = (M - pb).T.astype(np.float32); g = groups(f)
    blocks = []
    for k in use:
        oh = np.zeros((len(f), SIZES[k]), np.float32); oh[np.arange(len(f)), g[k]] = 1
        blocks.append((D[:, :, None] * oh[:, None, :]).reshape(len(f), -1))
    return np.hstack(blocks), f.ly.values - pb, pb, f.clean.values, f.ly.values

def fit(ws, use, lam):
    A = None; b = None
    for w in ws:
        X, r, _, m, _ = design(w, use); X = X[m]; r = r[m]
        A = X.T @ X if A is None else A + X.T @ X; b = X.T @ r if b is None else b + X.T @ r
    pen = []
    for k in use: pen += [lam[k]] * (nb * SIZES[k])
    return np.linalg.solve(A.astype(np.float64) + np.diag(pen), b.astype(np.float64))

def cv(use, lam, wins=INNER):
    out = {}
    for w in wins:
        tr = [x for x in INNER if x != w] if w in INNER else INNER
        beta = fit(tr, use, lam); X, r, pb, m, y = design(w, use)
        out[w] = (rmsle(y[m], pb[m]), rmsle(y[m], np.maximum(pb + X @ beta, 0)[m]))
    return out

if __name__ == "__main__":
    rows = []
    for use in (["all"], ["all", "fam"], ["all", "fam", "h"], ["all", "fam", "h", "promo", "state", "lvl"]):
        for base_l in (1e3, 1e4, 1e5):
            lam = {k: base_l * (1 if k == "all" else 3) for k in use}
            o = cv(use, lam); d = [o[w][1] - o[w][0] for w in INNER]
            rows.append(dict(use="+".join(use), lam=base_l, mean=np.mean(d), max=np.max(d), better=sum(x < 0 for x in d), **dict(zip(INNER, np.round(d, 6)))))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("pp/ml/out/ctx_stack_cv.csv", index=False)

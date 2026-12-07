import sys, time, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); from core import *
fr_, B = data()
def run(level, prm, rounds, alphas=(0.25, 0.5, 1.0)):
    tot = {a: [] for a in alphas}
    for w in INNER:
        tr = [x for x in INNER if x != w]; X, y, wv = stack(tr)
        key = pd.Series(wv) if level == "win" else pd.Series(wv) + "|" + X.fam.astype(str).values
        y2 = y - pd.Series(y).groupby(key.values).transform("mean").values
        mc = fit_lgb(X, y2, prm, rounds)
        f, M = fr_[w]; Xw = features(f, M, B); m = f.clean.values; pb = np.maximum(f.pb.values, 0)
        adj = mc[0].predict(Xw[mc[1]])
        g = np.zeros(len(f)) if level == "win" else Xw.fam.values
        adj = adj - pd.Series(adj).groupby(g).transform("mean").values
        b = rmsle(f.ly.values[m], pb[m])
        for a in alphas: tot[a].append(rmsle(f.ly.values[m], np.maximum(pb + a * adj, 0)[m]) - b)
    return {a: (round(np.mean(v), 6), int(sum(x < 0 for x in v))) for a, v in tot.items()}, tot
for level in ("win", "winfam"):
    for prm, r in ((dict(lr=0.03, leaves=15, mdl=400, ff=0.7, l2=10), 150), (dict(lr=0.03, leaves=31, mdl=1000, ff=0.5, l2=30), 300)):
        t = time.time(); s, tot = run(level, prm, r); print(level, prm["leaves"], r, s, f"{time.time()-t:.0f}s", flush=True)
        print("   theo kỳ α=0,5:", dict(zip(INNER, np.round(tot[0.5], 5))))

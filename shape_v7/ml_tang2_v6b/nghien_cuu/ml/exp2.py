import sys, time, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); from core import *
fr_, B = data()
def keys(X, wv, level):
    w = pd.Series(wv).astype(str).values
    if level == "winfam": return w + "|" + X.fam.astype(str).values
    if level == "winser": return w + "|" + X.fam.astype(str).values + "|" + X.store.astype(str).values
    if level == "winstore": return w + "|" + X.store.astype(str).values
def run(level, prm, rounds, alphas=(0.25, 0.5, 0.75)):
    tot = {a: [] for a in alphas}
    for w in INNER:
        tr = [x for x in INNER if x != w]; X, y, wv = stack(tr); k = keys(X, wv, level)
        y2 = y - pd.Series(y).groupby(k).transform("mean").values
        mc = fit_lgb(X, y2, prm, rounds)
        f, M = fr_[w]; Xw = features(f, M, B); m = f.clean.values; pb = np.maximum(f.pb.values, 0)
        adj = mc[0].predict(Xw[mc[1]]); kk = keys(Xw, np.array([w] * len(Xw)), level)
        adj = adj - pd.Series(adj).groupby(kk).transform("mean").values
        b = rmsle(f.ly.values[m], pb[m])
        for a in alphas: tot[a].append(rmsle(f.ly.values[m], np.maximum(pb + a * adj, 0)[m]) - b)
    return {a: (round(np.mean(v), 6), int(sum(x < 0 for x in v))) for a, v in tot.items()}, tot
prm = dict(lr=0.03, leaves=31, mdl=1000, ff=0.5, l2=30)
for level in ("winser", "winstore"):
    t = time.time(); s, tot = run(level, prm, 300); print(level, s, f"{time.time()-t:.0f}s", flush=True)
    print("   α=0,5:", dict(zip(INNER, np.round(tot[0.5], 5))))

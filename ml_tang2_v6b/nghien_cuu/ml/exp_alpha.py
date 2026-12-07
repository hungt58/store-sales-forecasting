"""Sàng lọc RẺ: Adaptive Alpha trên điều chỉnh ngoài mẫu (OOF) đã có (top3 v3, 1 seed, học trên 7 kỳ cũ \\ w).
α_g = (Σ adj·r + λ·α0) / (Σ adj² + λ)  theo nhóm g; đánh giá leave-one-window-out trên 7 kỳ trong, holdout test cuối.
Chạy: ML_ALLWIN=1 ML_V3=1 python pp/ml/exp_alpha.py"""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
OLD7 = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2"]
d = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value")
def cfg(r, seeds=(0,)):
    return dict(level=r.params_level, prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
                rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=list(seeds))
TOP = [cfg(r) for _, r in d.head(3).iterrows()]
fn = "pp/ml/out/cvadj_old7_9w_test.npy"
if not os.path.exists(fn):
    np.save(fn, np.mean([F.train_adj(t, OLD7, F.C["test"]["X"], "test") for t in TOP], axis=0))
W = OLD7 + ["p15b", "test"]
fr_, _ = data(); D = {}
for w in W:
    f = fr_[w][0]; c = F.C[w]; m = c["m"]; adj = np.load(f"pp/ml/out/cvadj_old7_9w_{w}.npy")
    r = c["y"] - c["pb"]; key = [f.store_nbr.values, f.family.values]
    rc = r - pd.Series(r).groupby(key).transform("mean").values
    sa = pd.Series(np.abs(adj)).groupby(key).transform("mean").values
    G = dict(all=np.zeros(len(f), int), fam=f.family.map(FAM).values, h=np.digitize(f.h.values, [3.5, 7.5, 11.5]), dow=f.dow.values,
             lvl=np.digitize(c["pb"], [1, 2.5, 4, 5.5]), amp=np.digitize(sa, [0.02, 0.04, 0.08]), zero=np.digitize(f.zero56.values, [0.02, 0.2]),
             hol=(f.hol_nat.values > 0).astype(int) * 2 + (f.hol_loc.values > 0), promo=(f.onpromotion.values > 0).astype(int))
    D[w] = dict(y=c["y"][m], pb=c["pb"][m], adj=adj[m], rc=rc[m], G={k: v[m] for k, v in G.items()})

def fit_alpha(ws, gk, lam, a0=0.6):
    num, den = {}, {}
    for w in ws:
        g = D[w]["G"][gk]; a = D[w]["adj"]
        for k in np.unique(g):
            s = g == k; num[k] = num.get(k, 0) + (a[s] * D[w]["rc"][s]).sum(); den[k] = den.get(k, 0) + (a[s] ** 2).sum()
    return {k: (num[k] + lam * a0) / (den[k] + lam) for k in num}

def score(w, al):
    z = D[w]; g = z["G"][GK]; A = np.array([al.get(k, 0.6) for k in g]) if isinstance(al, dict) else al
    return rmsle(z["y"], np.maximum(z["pb"] + A * z["adj"], 0)) - rmsle(z["y"], z["pb"])

rows = []
for a in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
    GK = "all"; rows.append(dict(method=f"global_{a}", cv=np.mean([score(w, a) for w in OLD7]), recent=np.mean([score(w, a) for w in ("p17h1", "val1", "val2")]),
                                 p15b=score("p15b", a), test=score("test", a)))
for GK in ("all", "fam", "h", "dow", "lvl", "amp", "zero", "hol", "promo"):
    for lam in (30, 300, 3000):
        cv = []
        for w in OLD7: cv.append(score(w, fit_alpha([x for x in OLD7 if x != w], GK, lam)))
        alh = fit_alpha(OLD7, GK, lam)
        rows.append(dict(method=f"{GK}_lam{lam}", cv=np.mean(cv), recent=np.mean(cv[4:]), p15b=score("p15b", alh), test=score("test", alh),
                         alphas=str({k: round(v, 2) for k, v in list(alh.items())[:12]})))
R = pd.DataFrame(rows); R.to_csv("pp/ml/out/exp_alpha.csv", index=False)
pd.set_option("display.width", 250); print(R.round(6).to_string())

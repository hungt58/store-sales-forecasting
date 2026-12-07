"""CV LOWO 7 kỳ trong cho LightGBM (R1), CatBoost (R4) và trung bình của chúng; holdout tách ngày lễ/không lễ."""
import sys, json, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
cands = {c["name"]: c for c in json.load(open("pp/ml/candidates.json"))}
L, Cb = cands["R1_winser_a040"], cands["R4_catboost_winser"]
rows = []
for w in INNER:
    tr = [x for x in INNER if x != w]; c = F.C[w]
    aL = F.train_adj(L, tr, c["X"], w); aC = F.train_adj(Cb, tr, c["X"], w)
    y, pb, m = c["y"], c["pb"], c["m"]; b = rmsle(y[m], pb[m]); r = dict(win=w)
    for nm, adj in (("lgb", aL), ("cat", aC), ("ens", (aL + aC) / 2)):
        for a in (0.3, 0.4, 0.5): r[f"{nm}_{a}"] = rmsle(y[m], np.maximum(pb + a * adj, 0)[m]) - b
    rows.append(r); print(r, flush=True)
T = pd.DataFrame(rows).set_index("win"); T.loc["TB"] = T.mean(); T.loc["so_ky_tot"] = (T.iloc[:-1] < 0).sum()
pd.set_option("display.width", 250); print(T.round(6).to_string()); T.to_csv("pp/ml/out/cv_ens.csv")

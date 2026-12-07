"""Đường cong học: số kỳ huấn luyện 3/4/5/6 → Δ trên từng kỳ trong (trung bình qua các tập con ngẫu nhiên). ML_V3=1."""
import sys, numpy as np, pandas as pd, itertools, random; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
r = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value").iloc[0]
c = dict(level="winser", prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
         rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=[0])
random.seed(0); res = {k: [] for k in (3, 4, 5, 6)}
for w in ["p16a", "p17h2", "val1", "val2", "test"]:
    pool = [x for x in INNER if x != w]
    for k in (3, 4, 5, 6):
        for sub in random.sample(list(itertools.combinations(pool, k)), min(2, len(list(itertools.combinations(pool, k))))):
            C = F.C[w]; adj = F.train_adj(c, list(sub), C["X"], w); y, pb, m = C["y"], C["pb"], C["m"]
            res[k].append(rmsle(y[m], np.maximum(pb + 0.4 * adj, 0)[m]) - rmsle(y[m], pb[m]))
    print(w, {k: round(np.mean(v[-2:]), 6) for k, v in res.items()}, flush=True)
print("TB theo số kỳ huấn luyện:", {k: round(np.mean(v), 6) for k, v in res.items()})

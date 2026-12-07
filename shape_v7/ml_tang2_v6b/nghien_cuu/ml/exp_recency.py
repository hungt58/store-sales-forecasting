"""Sàng lọc RẺ: trọng số theo độ gần thời gian (half-life, ngày) — 1 cấu hình tốt nhất v3, 1 seed, so sánh có cặp.
Chấm trên các kỳ gần Kaggle (p17h2, p17h1, val1, val2: LOWO) và holdout test (học trên 7 kỳ cũ, không thấy test).
Chạy: ML_ALLWIN=1 ML_V3=1 python pp/ml/exp_recency.py  → pp/ml/out/exp_recency.csv (checkpoint từng dòng)"""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
OLD7 = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2"]
r0 = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value").iloc[0]
base = dict(level=r0.params_level, prm=dict(lr=0.03, leaves=int(r0.params_leaves), mdl=int(r0.params_mdl), ff=float(r0.params_ff), l2=float(r0.params_l2), clip=float(r0.params_clip)),
            rounds=int(r0.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r0[f"params_drop_{g}"]], seeds=[0])
VAR = [("old7", OLD7, None), ("old7_hl365", OLD7, 365), ("old7_hl180", OLD7, 180), ("all8_hl365", OLD7 + ["p15b"], 365)]
out = "pp/ml/out/exp_recency.csv"; rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(r["win"], r["var"]) for r in rows}
for w in ["test", "val2", "val1", "p17h1", "p17h2"]:
    c = F.C[w]; y, pb, m = c["y"], c["pb"], c["m"]; b = rmsle(y[m], pb[m])
    for name, pool, hl in VAR:
        if (w, name) in done: continue
        adj = F.train_adj(dict(base, hl=hl), [x for x in pool if x != w], c["X"], w)
        np.save(f"pp/ml/out/rcadj_{name}_{w}.npy", adj)
        for a in (0.5, 0.6, 0.8):
            rows.append(dict(win=w, var=name, alpha=a, delta=rmsle(y[m], np.maximum(pb + a * adj, 0)[m]) - b))
        pd.DataFrame(rows).to_csv(out, index=False); print(w, name, [round(x["delta"], 6) for x in rows[-3:]], flush=True)
R = pd.DataFrame(rows); print(R.pivot_table(index="win", columns=["var", "alpha"], values="delta").round(6).to_string())
print(R.groupby(["var", "alpha"]).delta.mean().round(6))

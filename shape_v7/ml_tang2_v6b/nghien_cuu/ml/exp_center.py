"""Học được phần MỨC chuỗi không? So sánh cấp căn giữa mục tiêu: win (học cả mức chuỗi), winstore, winfam, winser (hiện tại).
1 cấu hình tốt nhất v3, LOWO 7 kỳ + holdout test (+ p15b). Chạy: ML_ALLWIN=1 ML_V3=1 python pp/ml/exp_center.py"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F, search as S; from core import *
OLD7 = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2"]
r0 = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value").iloc[0]
base = dict(prm=dict(lr=0.03, leaves=int(r0.params_leaves), mdl=int(r0.params_mdl), ff=float(r0.params_ff), l2=float(r0.params_l2), clip=float(r0.params_clip)),
            rounds=int(r0.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r0[f"params_drop_{g}"]], seeds=[0])
rows = []
for lv in ("win", "winstore", "winfam"):
    for w in OLD7 + ["test", "p15b"]:
        c = F.C[w]; y, pb, m = c["y"], c["pb"], c["m"]; b = rmsle(y[m], pb[m])
        adj = F.train_adj(dict(base, level=lv), [x for x in OLD7 if x != w], c["X"], w)
        # thành phần mức chuỗi của điều chỉnh (phần mới so với winser)
        lvl = pd.Series(adj).groupby(S.keys(c["X"], w, "winser")).transform("mean").values
        for a in (0.2, 0.4, 0.6):
            rows.append(dict(level=lv, win=w, alpha=a, delta=rmsle(y[m], np.maximum(pb + a * adj, 0)[m]) - b,
                             delta_level_only=rmsle(y[m], np.maximum(pb + a * lvl, 0)[m]) - b))
        np.save(f"pp/ml/out/ctadj_{lv}_{w}.npy", adj)
        pd.DataFrame(rows).to_csv("pp/ml/out/exp_center.csv", index=False); print(lv, w, [(round(r["delta"], 6), round(r["delta_level_only"], 6)) for r in rows[-3:]], flush=True)
R = pd.DataFrame(rows); R["grp"] = np.where(R.win.isin(OLD7), "cv7", R.win)
print(R.pivot_table(index=["level", "alpha"], columns="grp", values=["delta", "delta_level_only"]).round(6).to_string())

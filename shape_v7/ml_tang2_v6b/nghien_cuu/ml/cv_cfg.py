"""CV 7 kỳ + holdout với cấu hình tốt nhất vòng 2 (#12), so sánh bộ đặc trưng. Chạy: ML_V2=1 hoặc ML_V3=1 python pp/ml/cv_cfg.py"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
r = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value").iloc[0]
c = dict(level="winser", prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
         rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=[0, 1])
rows = []
for w in INNER + ["test"]:
    tr = [x for x in INNER if x != w]; C = F.C[w]; adj = F.train_adj(c, tr, C["X"], w); y, pb, m = C["y"], C["pb"], C["m"]; b = rmsle(y[m], pb[m])
    rows.append(dict(win=w, **{f"a{a}": rmsle(y[m], np.maximum(pb + a * adj, 0)[m]) - b for a in (0.4, 0.5, 0.6)}))
T = pd.DataFrame(rows).set_index("win"); I = T.loc[INNER]; T.loc["TB_7"] = I.mean(); T.loc["tot_7"] = (I < 0).sum()
tag = "v3" if V3 else "v2"; print(tag, "\n", T.round(6).to_string()); T.to_csv(f"pp/ml/out/cvcfg_{tag}.csv")

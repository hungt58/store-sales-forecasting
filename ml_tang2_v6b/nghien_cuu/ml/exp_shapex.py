"""V3 + đặc trưng từ mô hình hình dạng độc lập (shn, shx). So sánh có cặp với V3 không có chúng. 1 cấu hình tốt nhất, 1 seed.
LOWO 7 kỳ trong + holdout test; chấm trên nền sạch pb (như V3). Chạy: ML_V3=1 ML_SHAPEX=1 python pp/ml/exp_shapex.py"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import search as S; from core import *
r0 = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value").iloc[0]
prm = dict(lr=0.03, leaves=int(r0.params_leaves), mdl=int(r0.params_mdl), ff=float(r0.params_ff), l2=float(r0.params_l2), clip=float(r0.params_clip), seed=0)
drop0 = [c for g in ("branch", "hist", "promo", "cal", "ids") if r0[f"params_drop_{g}"] for c in S.GROUPS[g]]
rows = []
for name, drop in (("V3", drop0 + ["shn", "shx"]), ("V3+shape", drop0)):
    for wins in (INNER, ["test"]):
        d, _ = S.cv(prm, r0.params_level, int(r0.params_rounds), drop, wins=wins)
        for a in (0.4, 0.5, 0.6, 0.8):
            for w, v in zip(wins, d[a]): rows.append(dict(var=name, win=w, alpha=a, delta=v))
    print(name, "xong", flush=True); pd.DataFrame(rows).to_csv("pp/ml/out/exp_shapex.csv", index=False)
R = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(R[R.alpha == 0.6].pivot_table(index="win", columns="var", values="delta").round(6).to_string())
print(R[R.win != "test"].groupby(["var", "alpha"]).delta.mean().unstack().round(6).to_string())
print("test:", R[R.win == "test"].groupby(["var", "alpha"]).delta.mean().unstack().round(6).to_string())

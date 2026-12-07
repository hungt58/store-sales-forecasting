"""So sánh v1 vs v2 (đặc trưng hình dạng) với đúng cấu hình R1, cùng 7 kỳ LOWO + holdout test. Chạy: ML_V2=1 python pp/ml/cv_v2.py"""
import sys, json, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
c = [x for x in json.load(open("pp/ml/candidates.json")) if x["name"] == "R1_winser_a040"][0]; c["seeds"] = [0, 1]
rows = []
for w in INNER + ["test"]:
    tr = [x for x in INNER if x != w]; C = F.C[w]; adj = F.train_adj(c, tr, C["X"], w)
    y, pb, m = C["y"], C["pb"], C["m"]; b = rmsle(y[m], pb[m])
    rows.append(dict(win=w, **{f"a{a}": rmsle(y[m], np.maximum(pb + a * adj, 0)[m]) - b for a in (0.3, 0.4, 0.5, 0.6)})); print(rows[-1], flush=True)
T = pd.DataFrame(rows).set_index("win"); I = T.loc[INNER]; T.loc["TB_7"] = I.mean(); T.loc["tot_7"] = (I < 0).sum()
print(("V3" if V3 else "V2" if V2 else "V1"), "\n", T.round(6).to_string()); T.to_csv(f"pp/ml/out/cv_{'v3' if V3 else 'v2' if V2 else 'v1'}.csv")

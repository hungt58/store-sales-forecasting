"""Thêm kỳ huấn luyện có giúp không? So sánh LOWO: học trên 7 kỳ cũ \\ w  vs  học trên TẤT CẢ kỳ trong \\ w.
Chấm trên mọi kỳ trong + holdout test (test không bao giờ dùng để học ở đây).
Chạy: ML_ALLWIN=1 ML_V3=1 python pp/ml/cv_allwin.py [NTOP]   → pp/ml/out/cv_allwin_<nwin>w.csv"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
assert V3
NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else 3
d = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value")
def cfg(r, seeds=(0,)):
    return dict(level=r.params_level, prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
                rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=list(seeds))
TOP = [cfg(r) for _, r in d.head(NTOP).iterrows()]
OLD7 = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2"]
print("kỳ trong:", INNER, flush=True)
import os
out = f"pp/ml/out/cv_allwin_{len(LABELED)}w.csv"
rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {r["win"] for r in rows if r["train"] == "all"}
for w in INNER + ["test"]:
    if w in done: continue   # tiếp tục từ checkpoint
    c = F.C[w]; y, pb, m = c["y"], c["pb"], c["m"]; b = rmsle(y[m], pb[m])
    for tag, pool in (("old7", OLD7), ("all", INNER)):
        tr = [x for x in pool if x != w]
        adj = np.mean([F.train_adj(t, tr, c["X"], w) for t in TOP], axis=0)
        for a in (0.4, 0.5, 0.6):
            rows.append(dict(win=w, train=tag, ntrain=len(tr), alpha=a, delta=rmsle(y[m], np.maximum(pb + a * adj, 0)[m]) - b))
        np.save(f"pp/ml/out/cvadj_{tag}_{len(LABELED)}w_{w}.npy", adj)
    print(pd.DataFrame(rows[-6:]).round(6).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)   # checkpoint mỗi kỳ
R = pd.DataFrame(rows)
print(R.pivot_table(index=["win"], columns=["train", "alpha"], values="delta").round(6).to_string())
print("TB 7 kỳ cũ:", R[R.win.isin(OLD7)].groupby(["train", "alpha"]).delta.mean().round(6).to_dict())
print("TB mọi kỳ trong:", R[R.win != "test"].groupby(["train", "alpha"]).delta.mean().round(6).to_dict())
print("holdout test:", R[R.win == "test"].groupby(["train", "alpha"]).delta.mean().round(6).to_dict())

"""V3c: TB top-5 cấu hình v3 × 2 seed, học trên 8 kỳ, áp vào kag (α 0,6). Lưu pp/ml/out/adjk_V3top5.npy và xuất V3c.
Chạy: ML_V3=1 python pp/ml/finalize_v3_min.py"""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
assert V3 and os.environ.get("ML_SHAPEX", "0") != "1"
d = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value")
def cfg(r, seeds=(0, 1)):
    return dict(level=r.params_level, prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
                rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=list(seeds))
parts = []
for i, (_, r) in enumerate(d.head(5).iterrows()):
    fn = f"pp/ml/out/adjk_V3_cfg{i}.npy"
    if not os.path.exists(fn): np.save(fn, F.train_adj(cfg(r), LABELED, F.XK, "kag"))
    parts.append(np.load(fn)); print("V3 cfg", i, "xong", flush=True)
kT = np.mean(parts, axis=0); np.save("pp/ml/out/adjk_V3top5.npy", kT)
print(F.export("V3c_top5_a060", kT, 0.6))

"""V6: như V3c (top-5 cấu hình v3 × 2 seed, α 0,6, học trên 8 kỳ) + đặc trưng từ mô hình hình dạng độc lập (shn, shx).
V6a: α 0,6 | V6b: TB điều chỉnh (V6, V3c), α 0,6.   Chạy: ML_V3=1 ML_SHAPEX=1 python pp/ml/finalize_v6.py"""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
assert V3 and os.environ.get("ML_SHAPEX") == "1" and "p15b" not in LABELED
d = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value")
def cfg(r, seeds=(0, 1)):
    return dict(level=r.params_level, prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
                rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=list(seeds))
parts = []
for i, (_, r) in enumerate(d.head(5).iterrows()):
    fn = f"pp/ml/out/adjk_V6_cfg{i}.npy"
    if not os.path.exists(fn): np.save(fn, F.train_adj(cfg(r), LABELED, F.XK, "kag"))
    parts.append(np.load(fn)); print("cfg", i, "xong", flush=True)
kT = np.mean(parts, axis=0); np.save("pp/ml/out/adjk_V6top5.npy", kT); K3 = np.load("pp/ml/out/adjk_V3top5.npy")
print("corr V6 vs V3c:", round(np.corrcoef(kT, K3)[0, 1], 4))
for name, k in (("V6a_shapefeat_a060", kT), ("V6b_V6plusV3c_a060", (kT + K3) / 2)):
    print(F.export(name, k, 0.6), flush=True)

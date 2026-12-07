"""V4: top-5 cấu hình v3 × 2 seed, học trên 9 kỳ có nhãn (thêm p15b) với trọng số độ gần thời gian half-life 365 ngày (so với 16/8/2017).
V4a: α 0,6 | V4b: TB điều chỉnh (V3 top5, V4), α 0,6.   Chạy: ML_ALLWIN=1 ML_V3=1 python pp/ml/finalize_v4.py"""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
assert V3 and "p15b" in LABELED
d = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value")
def cfg(r, seeds=(0, 1)):
    return dict(level=r.params_level, prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
                rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=list(seeds), hl=365, ref_date="2017-08-16")
TOP = [cfg(r) for _, r in d.head(5).iterrows()]
parts = []
for i, t in enumerate(TOP):   # checkpoint từng cấu hình
    fn = f"pp/ml/out/adjk_V4_cfg{i}.npy"
    if not os.path.exists(fn): np.save(fn, F.train_adj(t, LABELED, F.XK, "kag"))
    parts.append(np.load(fn)); print("cfg", i, "xong", flush=True)
kT = np.mean(parts, axis=0); np.save("pp/ml/out/adjk_V4top5.npy", kT)
K3 = np.load("pp/ml/out/adjk_V3top5.npy"); print("corr V4 vs V3:", round(np.corrcoef(kT, K3)[0, 1], 4))
for name, k in (("V4a_9win_hl365_a060", kT), ("V4b_V3plusV4_a060", (kT + K3) / 2)):
    print(F.export(name, k, 0.6), flush=True)

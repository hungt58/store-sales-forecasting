"""Điều chỉnh hình dạng cho kag với ĐẶC TRƯNG tính trên nền v23b (mô hình học trên 8 kỳ cũ như V3c/V6).
ML_V3=1 [ML_SHAPEX=1] python pp/ml/finalize_combo.py <tag>  → pp/ml/out/adjk_<tag>_v23f.npy (thứ tự frames_ml kag)"""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
tag = sys.argv[1]
fr_, B = data(); f, M = fr_["kag"]; f = f.reset_index(drop=True)
k = pd.read_csv("/home/claude/work/v23/dump/keys_kag.csv", parse_dates=["date"]); k["v23"] = np.load("/home/claude/work/v23/dump/v23b_routed_nohub_kag.npy")
v23 = f[["date", "store_nbr", "family"]].merge(k, on=["date", "store_nbr", "family"], how="left").v23.values; assert np.isfinite(v23).all()
f2 = f.copy(); f2["pb"] = v23; XK2 = features(f2, M, B)
d = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value")
def cfg(r, seeds=(0, 1)):
    return dict(level=r.params_level, prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
                rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=list(seeds))
parts = []
for i, (_, r) in enumerate(d.head(5).iterrows()):
    fn = f"pp/ml/out/adjk_{tag}_v23f_cfg{i}.npy"
    if not os.path.exists(fn): np.save(fn, F.train_adj(cfg(r), LABELED, XK2, "kag"))
    parts.append(np.load(fn)); print(tag, "cfg", i, "xong", flush=True)
np.save(f"pp/ml/out/adjk_{tag}_v23f.npy", np.mean(parts, axis=0)); print("ok")

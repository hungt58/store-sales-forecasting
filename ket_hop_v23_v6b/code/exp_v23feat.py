"""Đổi nền khi dự đoán: mô hình học sai số (V6: V3 + đặc trưng hình dạng) học trên 7 kỳ cũ (nền cũ),
khi áp vào val2/test tính đặc trưng với nền = v23b thay vì nền cũ. So sánh Δ trên nền v23b. 1 cấu hình tốt nhất, 1 seed.
Chạy: ML_V3=1 ML_SHAPEX=1 python pp/ml/exp_v23feat.py"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import search as S; from core import *
r0 = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value").iloc[0]
prm = dict(lr=0.03, leaves=int(r0.params_leaves), mdl=int(r0.params_mdl), ff=float(r0.params_ff), l2=float(r0.params_l2), clip=float(r0.params_clip), seed=0)
drop = [c for g in ("branch", "hist", "promo", "cal", "ids") if r0[f"params_drop_{g}"] for c in S.GROUPS[g]]
fr_, B = data(); V = "/home/claude/work/v23/dump"
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
for w in ("val2", "test"):
    tr = [x for x in INNER if x != w]
    X = pd.concat([S.C[x]["X"][S.C[x]["m"]] for x in tr], ignore_index=True)
    r = np.concatenate([(S.C[x]["y"] - S.C[x]["pb"])[S.C[x]["m"]] for x in tr]); wv = np.concatenate([[x] * int(S.C[x]["m"].sum()) for x in tr])
    r = r - pd.Series(r).groupby(S.keys(X, wv, "winser")).transform("mean").values
    model, cols = fit_lgb(X, r, prm, int(r0.params_rounds), drop=drop)
    f, M = fr_[w]; f = f.reset_index(drop=True)
    k = pd.read_csv(f"{V}/keys_{w}.csv", parse_dates=["date"]); k["v23"] = np.load(f"{V}/v23b_routed_nohub_{w}.npy")
    v23 = f[["date", "store_nbr", "family"]].merge(k, on=["date", "store_nbr", "family"], how="left").v23.values; assert np.isfinite(v23).all()
    f2 = f.copy(); f2["pb"] = v23
    key = S.keys(S.C[w]["X"], w, "winser")
    a_old = model.predict(S.C[w]["X"][cols]); a_old -= pd.Series(a_old).groupby(key).transform("mean").values
    X2 = features(f2, M, B); a_new = model.predict(X2[cols]); a_new -= pd.Series(a_new).groupby(key).transform("mean").values
    y = f.ly.values; base = np.maximum(v23, 0); sch = (f.family == "SCHOOL AND OFFICE SUPPLIES").values; b0 = rm(y - base)
    np.save(f"pp/ml/out/v23feat_{w}.npy", np.vstack([a_old, a_new]))
    for nm, a in (("đặc trưng nền cũ", a_old), ("đặc trưng nền v23b", a_new)):
        print(w, nm, {al: (round(rm(y - np.maximum(base + al * a, 0)) - b0, 6), round(rm(y - np.maximum(base + al * np.where(sch, 0, a), 0)) - b0, 6)) for al in (0.4, 0.6, 0.8)}, flush=True)

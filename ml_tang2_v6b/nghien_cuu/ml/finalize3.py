"""Vòng 2 (đặc trưng hình dạng). Chạy: ML_V2=1 python pp/ml/finalize3.py
V2a: TB top-5 cấu hình v2, α 0,4 | V2b: cấu hình tốt nhất, 3 seed, α 0,4 | V2c: top-5, α 0,5
V2d: TB(top-5 v2, R1 v1), α 0,4 | V2e: V2a giữ SCHOOL như mốc."""
import sys, pickle, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
assert V2
d = pd.read_csv("pp/ml/out/search_trials_v2.csv").sort_values("value")
def cfg(r, seeds=(0, 1)):
    return dict(level=r.params_level, prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
                rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=list(seeds))
TOP = [cfg(r) for _, r in d.head(5).iterrows()]; BEST = cfg(d.iloc[0], (0, 1, 2))
c = F.C["test"]; y, pb, m = c["y"], c["pb"], c["m"]; f = F.fr_["test"][0]
hol = f.date.isin(pd.to_datetime(["2017-08-10", "2017-08-11", "2017-08-12", "2017-08-13"])).values; ns = (f.family != SCH).values
def hold(adj, a, school=True):
    q = np.maximum(pb + a * adj, 0); q = q if school else np.where(ns, q, pb)
    return round(rmsle(y[m], q[m]) - rmsle(y[m], pb[m]), 6), round(((y - q) ** 2 - (y - pb) ** 2)[m & ~hol].sum() / m.sum() / (2 * 0.377), 6)
hT = np.mean([F.train_adj(t, INNER, c["X"], "test") for t in TOP], axis=0)
kT = np.mean([F.train_adj(t, LABELED, F.XK, "kag") for t in TOP], axis=0)
hB = F.train_adj(BEST, INNER, c["X"], "test"); kB = F.train_adj(BEST, LABELED, F.XK, "kag")
A1 = pickle.load(open("pp/ml/out/holdout_adj.pkl", "rb"))["R1_winser_a040"]; K1 = np.load("pp/ml/out/adjk_R1_winser_a040.npy")
np.save("pp/ml/out/adjk_V2top5.npy", kT); np.save("pp/ml/out/adjk_V2best.npy", kB)
print("corr kag: top5 vs R1", round(np.corrcoef(kT, K1)[0, 1], 3))
rows = []
for name, h, k, a, sch in (("V2a_top5_a040", hT, kT, 0.4, True), ("V2b_best_a040", hB, kB, 0.4, True), ("V2c_top5_a050", hT, kT, 0.5, True),
                           ("V2d_top5_plus_R1_a040", (hT + A1) / 2, (kT + K1) / 2, 0.4, True), ("V2e_top5_a040_noSCH", hT, kT, 0.4, False)):
    hd = hold(h, a, sch); info = F.export(name, k, a, school=sch); rows.append(dict(name=name, hold=hd[0], hold_khong_le=hd[1], **info)); print(rows[-1], flush=True)
print("đối chiếu R1 (đã nộp 0,36608):", hold(A1, 0.4))
pd.DataFrame(rows).to_csv("pp/ml/out/final_v2.csv", index=False)

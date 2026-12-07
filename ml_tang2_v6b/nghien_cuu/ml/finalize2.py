"""Ứng viên tổng hợp: R6 = TB 5 cấu hình LightGBM tốt nhất (Optuna), α = 0,3; R3b = winfam bỏ SCHOOL; R7 = TB LightGBM(R1)+CatBoost(R4).
Chấm holdout (học 7 kỳ trong) rồi học 8 kỳ, áp kag. Chạy: python pp/ml/finalize2.py"""
import sys, json, numpy as np, pandas as pd; sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
import finalize as F; from core import *
d = pd.read_csv("pp/ml/out/search_trials.csv").sort_values("value")
def cfg(r):
    return dict(level=r.params_level, prm=dict(lr=0.03, leaves=int(r.params_leaves), mdl=int(r.params_mdl), ff=float(r.params_ff), l2=float(r.params_l2), clip=float(r.params_clip)),
                rounds=int(r.params_rounds), drop=[g for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"]], seeds=[0, 1])
TOP = [cfg(r) for _, r in d[d.params_level == "winser"].head(5).iterrows()]
c = F.C["test"]; y, pb, m = c["y"], c["pb"], c["m"]; f = F.fr_["test"][0]
hol = f.date.isin(pd.to_datetime(["2017-08-10", "2017-08-11", "2017-08-12", "2017-08-13"])).values; ns = (f.family != SCH).values
def hold(adj, a, school=True):
    q = np.maximum(pb + a * adj, 0); q = q if school else np.where(ns, q, pb)
    return rmsle(y[m], q[m]) - rmsle(y[m], pb[m]), (((y - q) ** 2 - (y - pb) ** 2)[m & ~hol].sum() / m.sum())
adjH = np.mean([F.train_adj(t, INNER, c["X"], "test") for t in TOP], axis=0)
adjK = np.mean([F.train_adj(t, LABELED, F.XK, "kag") for t in TOP], axis=0); np.save("pp/ml/out/adjk_R6.npy", adjK)
rep = []
for a in (0.3, 0.4): print("R6 top5 α", a, "holdout Δ, ΔMSE ngày không lễ:", np.round(hold(adjH, a), 6), flush=True)
rep.append(dict(name="R6_top5_winser_a030", **F.export("R6_top5_winser_a030", adjK, 0.3)))
cands = {x["name"]: x for x in json.load(open("pp/ml/candidates.json"))}
import pickle; A = pickle.load(open("pp/ml/out/holdout_adj.pkl", "rb"))
print("R3 winfam bỏ SCHOOL α0,2 holdout:", np.round(hold(A["R3_winfam"], 0.2, school=False), 6))
rep.append(dict(name="R3b_winfam_noSCH", **F.export("R3b_winfam_noSCH", np.load("pp/ml/out/adjk_R3_winfam.npy"), cands["R3_winfam"]["alpha"], school=False)))
e = (A["R1_winser_a040"] + A["R4_catboost_winser"]) / 2; print("R7 LGB+Cat α0,4 holdout:", np.round(hold(e, 0.4), 6))
ek = (np.load("pp/ml/out/adjk_R1_winser_a040.npy") + np.load("pp/ml/out/adjk_R4_catboost_winser.npy")) / 2
rep.append(dict(name="R7_lgb_cat_a040", **F.export("R7_lgb_cat_a040", ek, 0.4)))
print("R1 α0,4 ngày không lễ:", np.round(hold(A["R1_winser_a040"], 0.4), 6), "| R5 bỏ SCH:", np.round(hold(A["R1_winser_a040"], 0.4, school=False), 6))
print(pd.DataFrame(rep).to_string())

"""Bước cuối: chấm các ứng viên trên HOLDOUT test (học trên 7 kỳ trong), rồi học lại trên cả 8 kỳ, áp vào kag, xuất submission.
Ứng viên đọc từ pp/ml/candidates.json (do người chạy chọn từ kết quả search). Chạy: python pp/ml/finalize.py"""
import sys, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, "pp/ml"); sys.path.insert(0, "pp")
from core import *
import search as S
from catboost import CatBoostRegressor

fr_, B = data()
C = S.C
KAG = fr_["kag"][0]; XK = features(KAG, fr_["kag"][1], B)
import os
REF = os.environ.get("REF_SUB", "inputs/submission_v18d_H2_amp28_p16_non_school.csv")
OUT = os.environ.get("OUT_DIR", "outputs"); os.makedirs(OUT, exist_ok=True)

def train_adj(cfg, train_wins, Xt, wt):
    """Trả về điều chỉnh đã căn giữa cho tập Xt (kỳ wt) — TB nhiều seed."""
    X = pd.concat([C[x]["X"][C[x]["m"]] for x in train_wins], ignore_index=True)
    r = np.concatenate([(C[x]["y"] - C[x]["pb"])[C[x]["m"]] for x in train_wins])
    wv = np.concatenate([[x] * int(C[x]["m"].sum()) for x in train_wins])
    r = r - pd.Series(r).groupby(S.keys(X, wv, cfg["level"])).transform("mean").values
    drop = [c for g in cfg.get("drop", []) for c in S.GROUPS[g]]
    wt_ = None
    if cfg.get("hl"):   # trọng số theo độ gần thời gian: 0,5^(|tuổi| / half-life)
        t0 = pd.Timestamp(cfg.get("ref_date") or (fr_[wt][0].date.min() if wt in fr_ else "2017-08-16"))
        wmap = {x: 0.5 ** (abs((fr_[x][0].date.min() - t0).days) / cfg["hl"]) for x in train_wins}
        wt_ = np.array([wmap[x] for x in wv]); wt_ = wt_ / wt_.mean()
    adj = np.zeros(len(Xt))
    for seed in cfg.get("seeds", [0, 1, 2]):
        if cfg.get("learner", "lgb") == "lgb":
            model, cols = fit_lgb(X, r, dict(cfg["prm"], seed=seed), cfg["rounds"], drop=drop, weight=wt_); a = model.predict(Xt[cols])
        else:
            cols = [c for c in X.columns if c not in drop]; cat = [c for c in CAT if c in cols]
            m = CatBoostRegressor(iterations=cfg["rounds"], learning_rate=0.05, depth=cfg["prm"].get("depth", 6), l2_leaf_reg=cfg["prm"].get("l2", 10),
                                  min_data_in_leaf=cfg["prm"].get("mdl", 400), loss_function="RMSE", random_seed=seed, verbose=0, thread_count=2)
            m.fit(X[cols].astype({c: int for c in cat}), np.clip(r, -3, 3), cat_features=cat); a = m.predict(Xt[cols].astype({c: int for c in cat}))
        adj += a / len(cfg.get("seeds", [0, 1, 2]))
    return adj - pd.Series(adj).groupby(S.keys(Xt, wt, cfg["level"])).transform("mean").values

def holdout(cfg):
    adj = train_adj(cfg, INNER, C[HOLDOUT]["X"], HOLDOUT)
    y, pb, m = C[HOLDOUT]["y"], C[HOLDOUT]["pb"], C[HOLDOUT]["m"]; f = fr_[HOLDOUT][0]
    b = rmsle(y[m], pb[m]); res = {}
    for a in sorted(set([cfg["alpha"], cfg["alpha"] / 2])):
        q = np.maximum(pb + a * adj, 0); res[a] = rmsle(y[m], q[m]) - b
        ns = (f.family != SCH).values
        res[f"{a}_noSCH"] = rmsle(y[m], np.where(ns, q, pb)[m]) - b
    return res, adj

def export(name, adj_k, alpha, school=True):
    _, D, _ = pickle.load(open("repro_cache.pkl", "rb")); ids = D["kag"]["id"].values
    ss = pd.read_csv("data/sample_submission.csv"); ref = pd.read_csv(REF, float_precision="round_trip")
    base = ss[["id"]].merge(ref, on="id").sales.values; LB = np.log1p(base)
    a = pd.Series(alpha * adj_k, index=ids).reindex(ss.id).values
    fam = pd.Series(KAG.family.values, index=ids).reindex(ss.id).values
    if not school: a = np.where(fam == SCH, 0.0, a)
    q = np.where(a != 0, np.expm1(np.maximum(LB + a, 0)), base)
    assert len(q) == 28512 and np.isfinite(q).all() and (q >= 0).all()
    fn = f"{OUT}/submission_v18d_ml_{name}.csv"; pd.DataFrame({"id": ss.id, "sales": q}).to_csv(fn, index=False)
    dl = np.log1p(q) - LB
    return dict(file=os.path.basename(fn), rows_changed=int((q != base).sum()), rms_dlog=float(np.sqrt((dl ** 2).mean())),
                max_abs=float(np.abs(dl).max()), sum_pct=float(100 * (q.sum() / base.sum() - 1)))

if __name__ == "__main__":
    cands = json.load(open("pp/ml/candidates.json")); rep = []; ADJ = {}
    for c in cands:
        r, adj_h = holdout(c); ADJ[c["name"]] = adj_h
        print(c["name"], "holdout test Δ:", {k: round(v, 6) for k, v in r.items()}, flush=True)
        adj_k = train_adj(c, LABELED, XK, "kag")
        info = export(c["name"], adj_k, c["alpha"], school=c.get("school", True))
        rep.append(dict(name=c["name"], **{f"hold_{k}": v for k, v in r.items()}, **info)); np.save(f"pp/ml/out/adjk_{c['name']}.npy", adj_k)
    pickle.dump(ADJ, open("pp/ml/out/holdout_adj.pkl", "wb"))
    pd.DataFrame(rep).to_csv("pp/ml/out/final_report.csv", index=False); print(pd.DataFrame(rep).round(6).to_string())

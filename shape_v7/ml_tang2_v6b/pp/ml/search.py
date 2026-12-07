"""Tầng 3: Optuna tự tìm cấu hình mô hình học sai số (residual) trên 7 kỳ trong (LOWO), KHÔNG chạm kỳ test (holdout).
Mục tiêu = TB Δ RMSLE + 0,25·max Δ (ưu tiên nhất quán giữa các kỳ). α chọn trên lưới trong mỗi trial.
Kết quả: pp/ml/out/search_trials.csv.   Chạy: python pp/ml/search.py N_TRIALS"""
import sys, time, json, numpy as np, pandas as pd, optuna
sys.path.insert(0, "pp/ml"); from core import *
optuna.logging.set_verbosity(optuna.logging.WARNING)
import os; os.makedirs("pp/ml/out", exist_ok=True)
fr_, B = data()
C = {}
for w in LABELED:
    f, M = fr_[w]; X = features(f, M, B)
    C[w] = dict(X=X, y=f.ly.values, pb=np.maximum(f.pb.values, 0), m=f.clean.values)

def keys(X, w, level):
    a = np.array([w] * len(X)) if isinstance(w, str) else np.asarray(w)
    if level == "win": return pd.Series(a).astype(str).values
    if level == "winstore": return pd.Series(a).astype(str).values + "|" + X.store.astype(str).values
    if level == "winfam": return pd.Series(a).astype(str).values + "|" + X.fam.astype(str).values
    return pd.Series(a).astype(str).values + "|" + X.fam.astype(str).values + "|" + X.store.astype(str).values

BRANCH = [f"d_{i}" for i in range(len(B))]
GROUPS = {"branch": BRANCH, "hist": ["pb_m7", "pb_m14", "pb_m28", "pb_m56", "pb_sdow_mean", "pb_last1", "pb_ly364", "m7_m28", "m28_m56"],
          "promo": ["promo", "promo28", "dpromo", "dpromo_ser"], "cal": ["dom", "hol_nat", "hol_loc"], "ids": ["store", "city", "cluster"]}
ALPHAS = np.round(np.arange(0.1, 1.01, 0.1), 2)

def cv(prm, level, rounds, drop, wins=INNER, return_adj=False):
    deltas = {a: [] for a in ALPHAS}; adjs = {}
    for w in wins:
        tr = [x for x in INNER if x != w] if w in INNER else INNER
        X = pd.concat([C[x]["X"][C[x]["m"]] for x in tr], ignore_index=True)
        r = np.concatenate([(C[x]["y"] - C[x]["pb"])[C[x]["m"]] for x in tr])
        wv = np.concatenate([[x] * int(C[x]["m"].sum()) for x in tr])
        k = keys(X, wv, level); r = r - pd.Series(r).groupby(k).transform("mean").values
        model, cols = fit_lgb(X, r, prm, rounds, drop=drop)
        Xw = C[w]["X"]; adj = model.predict(Xw[cols]); adj = adj - pd.Series(adj).groupby(keys(Xw, w, level)).transform("mean").values
        adjs[w] = adj; y, pb, m = C[w]["y"], C[w]["pb"], C[w]["m"]; b = rmsle(y[m], pb[m])
        for a in ALPHAS: deltas[a].append(rmsle(y[m], np.maximum(pb + a * adj, 0)[m]) - b)
    return deltas, adjs

def objective(trial):
    prm = dict(lr=0.03, leaves=trial.suggest_int("leaves", 7, 63, log=True), mdl=trial.suggest_int("mdl", 200, 4000, log=True),
               ff=trial.suggest_float("ff", 0.3, 0.9), l2=trial.suggest_float("l2", 1, 100, log=True), clip=trial.suggest_float("clip", 1.0, 4.0))
    rounds = trial.suggest_int("rounds", 80, 700, log=True)
    level = trial.suggest_categorical("level", ["winfam", "winser"])
    drop = [c for g, cs in GROUPS.items() if trial.suggest_categorical(f"drop_{g}", [False, True]) for c in cs]
    t = time.time(); d, _ = cv(prm, level, rounds, drop)
    sc = {a: np.mean(v) + 0.25 * np.max(v) for a, v in d.items()}; a = min(sc, key=sc.get)
    trial.set_user_attr("alpha", float(a)); trial.set_user_attr("mean", float(np.mean(d[a]))); trial.set_user_attr("max", float(np.max(d[a])))
    trial.set_user_attr("n_better", int(sum(x < 0 for x in d[a]))); trial.set_user_attr("per", json.dumps(dict(zip(INNER, np.round(d[a], 6).tolist()))))
    print(f"#{trial.number} {level} a={a} mean={np.mean(d[a]):+.6f} max={np.max(d[a]):+.6f} better={sum(x<0 for x in d[a])}/7 {time.time()-t:.0f}s", flush=True)
    return sc[a]

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=12))
    st.enqueue_trial(dict(leaves=31, mdl=1000, ff=0.5, l2=30, clip=3.0, rounds=300, level="winser", **{f"drop_{g}": False for g in GROUPS}))
    st.enqueue_trial(dict(leaves=43, mdl=2820, ff=0.636, l2=6.78, clip=3.81, rounds=437, level="winser", **{f"drop_{g}": False for g in GROUPS}))
    cb = lambda study, t: study.trials_dataframe().to_csv(f'pp/ml/out/search_trials{"_v2" if V2 else ""}.csv', index=False)
    st.optimize(objective, n_trials=n, callbacks=[cb])
    df = st.trials_dataframe(); df.to_csv(f"pp/ml/out/search_trials{'_v2' if V2 else ''}.csv", index=False)
    print("TỐT NHẤT:", st.best_params, st.best_trial.user_attrs)

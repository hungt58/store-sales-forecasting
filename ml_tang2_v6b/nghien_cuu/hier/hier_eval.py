"""Chấm nhánh phân cấp: (1) RMSE cấp trên của dự báo trực tiếp vs tổng hợp từ pb (bottom-up),
(2) hoà giải: pb' = pb + λs·cs + λf·cf  (cs, cf = Â − P̄ quy về chuỗi đang hoạt động), λ học LOWO trên 7 kỳ trong, test là holdout,
(3) cộng thêm điều chỉnh ML OOF (α 0,6) để đo phần bổ trợ với V3.   Chạy: python pp/hier/hier_eval.py"""
import pickle, sys, numpy as np, pandas as pd
z = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
INNER = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2"]; ALL = INNER + ["test", "p15b"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))

def corr(f, pbv, level, shape_only=False):
    """cs cho mỗi dòng của f: (Â − P̄) / tỷ lệ chuỗi hoạt động, chỉ áp vào chuỗi hoạt động."""
    key = "store_nbr" if level == "store" else "family"
    E = pd.read_pickle(f"pp/hier/out/agg_{level}_{f.win.iloc[0]}.pkl")
    g = [f[key], f.date]; act = (f.zero56.values < 0.5)
    Pbar = pd.Series(pbv).groupby(g).transform("mean").values
    fa = pd.Series(act.astype(float)).groupby(g).transform("mean").values
    Ah = f[[key, "date"]].merge(E.rename(columns={"key": key}), on=[key, "date"], how="left").pred.values
    c = (Ah - Pbar) / np.maximum(fa, 0.2); c = np.where(act, c, 0.0)
    if shape_only: c = c - pd.Series(c).groupby([f.store_nbr.values, f.family.values]).transform("mean").values
    return np.nan_to_num(c), Ah, Pbar

D = {}
for w in ALL:
    f = z[w][0].copy(); f["win"] = w; pb = np.maximum(f.pb.values, 0); m = f.clean.values; y = f.ly.values
    adj = np.load(f"pp/ml/out/cvadj_old7_9w_{w}.npy")
    row = dict(win=w, base=rm((y - pb)[m]))
    cols = {}
    for level in ("store", "fam"):
        c, Ah, Pbar = corr(f, pb, level); cs, _, _ = corr(f, pb, level, True)
        key = "store_nbr" if level == "store" else "family"
        tru = pd.Series(y).groupby([f[key], f.date]).transform("mean").values
        u = ~pd.DataFrame({"k": f[key], "d": f.date}).duplicated().values & m
        row[f"{level}_rmse_bottomup"] = rm((tru - Pbar)[u]); row[f"{level}_rmse_direct"] = rm((tru - Ah)[u])
        cols[level] = c; cols[level + "_shape"] = cs
    D[w] = dict(y=y[m], pb=pb[m], adj=adj[m], **{k: v[m] for k, v in cols.items()}); print(row, flush=True)

def fit(ws, feats, use_adj):
    X = np.vstack([np.column_stack([D[w][k] for k in feats]) for w in ws])
    r = np.concatenate([D[w]["y"] - D[w]["pb"] - (0.6 * D[w]["adj"] if use_adj else 0) for w in ws])
    return np.linalg.solve(X.T @ X + 1e-3 * np.eye(len(feats)), X.T @ r)
def delta(w, feats, lam, use_adj):
    d = D[w]; q = d["pb"] + (0.6 * d["adj"] if use_adj else 0) + sum(l * d[k] for l, k in zip(lam, feats))
    b = d["pb"] + (0.6 * d["adj"] if use_adj else 0)
    return rm(d["y"] - np.maximum(q, 0)) - rm(d["y"] - b)
rows = []
for feats in (["store"], ["fam"], ["store", "fam"], ["store_shape"], ["fam_shape"], ["store_shape", "fam_shape"]):
    for use_adj in (False, True):
        cv = [delta(w, feats, fit([x for x in INNER if x != w], feats, use_adj), use_adj) for w in INNER]
        lam = fit(INNER, feats, use_adj)
        rows.append(dict(feats="+".join(feats), on_V3=use_adj, lam=np.round(lam, 3).tolist(), cv=np.mean(cv), worst=np.max(cv), better=sum(x < 0 for x in cv),
                         recent=np.mean(cv[4:]), test=delta("test", feats, lam, use_adj), p15b=delta("p15b", feats, lam, use_adj)))
R = pd.DataFrame(rows); pd.set_option("display.width", 250); print(R.round(6).to_string()); R.to_csv("pp/hier/out/hier_eval.csv", index=False)

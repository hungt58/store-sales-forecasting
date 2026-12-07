import pickle, numpy as np, pandas as pd
fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]; st = pd.read_csv("data/stores.csv").set_index("store_nbr")
tr = pd.read_csv("data/train.csv", parse_dates=["date"]); tr = tr[tr.family == "SCHOOL AND OFFICE SUPPLIES"]
LS = np.log1p(tr.pivot(index="date", columns="store_nbr", values="sales"))
SIERRA = {"Pichincha", "Tungurahua", "Chimborazo", "Cotopaxi", "Imbabura", "Bolivar", "Azuay", "Loja", "Pastaza", "Santo Domingo de los Tsachilas"}
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
for w, Y in (("p15b", 2015), ("p16b", 2016), ("kag", 2017)):
    f = fr[w][0].reset_index(drop=True); s = (f.family == "SCHOOL AND OFFICE SUPPLIES").values
    g = f[s].copy(); g["base"] = np.maximum(g.p, 0); cur = LS.loc[f"{Y}-08-02":f"{Y}-08-15"].mean()
    a = g.groupby("store_nbr").agg(base=("base", "mean"), ly=("ly", "mean") if w != "kag" else ("base", "mean"))
    a["cur"] = cur.reindex(a.index); a["sierra"] = st.loc[a.index, "state"].isin(SIERRA).values
    a["jump_base"] = a.base - a.cur; a["jump_true"] = a.ly - a.cur
    print(w, a[a.cur > 0.5].groupby("sierra")[["jump_base", "jump_true"]].mean().round(3).to_dict(), "n", a[a.cur > 0.5].groupby("sierra").size().to_dict())

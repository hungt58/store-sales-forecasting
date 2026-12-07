"""Luật SCHOOL cuối tháng 8: mức 16–31/8 = mức 2–15/8 của chuỗi + bước nhảy TB vùng (Sierra/Costa) của các năm trước.
Backtest đúng thời gian: p16b dùng bước nhảy 2015. Đối chứng (KHÔNG đúng thời gian, chỉ xem độ ổn định): p15b dùng 2016."""
import pickle, numpy as np, pandas as pd
fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]; st = pd.read_csv("data/stores.csv").set_index("store_nbr")
tr = pd.read_csv("data/train.csv", parse_dates=["date"]); tr = tr[tr.family == "SCHOOL AND OFFICE SUPPLIES"]
LS = np.log1p(tr.pivot(index="date", columns="store_nbr", values="sales"))
SIERRA = {"Pichincha", "Tungurahua", "Chimborazo", "Cotopaxi", "Imbabura", "Bolivar", "Azuay", "Loja", "Pastaza", "Santo Domingo de los Tsachilas"}
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
def stats(Y):
    g = lambda a, b: LS.loc[f"{Y}-{a}":f"{Y}-{b}"].mean()
    d = pd.DataFrame({"cur": g("08-02", "08-15"), "mom": g("08-02", "08-15") - g("07-05", "07-18")})
    if Y < 2017: d["T"] = g("08-16", "08-31") - d.cur
    d["sierra"] = st.loc[d.index, "state"].isin(SIERRA).values; return d[d.cur > 0.5]
for Y in (2015, 2016, 2017):
    d = stats(Y); print(Y, d.groupby("sierra")[[c for c in ("mom", "T") if c in d]].agg(["mean", "std"]).round(3).to_dict())
def apply(w, Tsrc, lam_list=(0.25, 0.5, 0.75, 1.0)):
    Y = int(fr[w][0].date.min().year); d = stats(Y); jump = d.sierra.map(Tsrc); lvl = d.cur + jump
    f = fr[w][0].reset_index(drop=True); m = f.clean.values; s = (f.family == "SCHOOL AND OFFICE SUPPLIES").values; y = f.ly.values; base = np.maximum(f.p.values, 0)
    stn = f.store_nbr.values; Lh = pd.Series(stn).map(lvl).values
    pbar = pd.Series(np.where(s, base, np.nan)).groupby(stn).transform("mean").values
    x = np.where(s & np.isfinite(Lh), np.nan_to_num(Lh - pbar), 0)
    return {l: round(rm((y - np.maximum(base + l * x, 0))[m]) - rm((y - base)[m]), 5) for l in lam_list}, round(x[s & m].mean(), 3)
T15 = stats(2015).groupby("sierra")["T"].mean(); T16 = stats(2016).groupby("sierra")["T"].mean()
print("p16b (bước nhảy 2015, đúng thời gian):", apply("p16b", T15))
print("p15b (bước nhảy 2016, KHÔNG đúng thời gian — chỉ xem ổn định):", apply("p15b", T16))

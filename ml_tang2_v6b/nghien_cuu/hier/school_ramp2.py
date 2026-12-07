"""SCHOOL cuối tháng 8: học quan hệ 'đà tăng đến 15/8' → 'mức tăng 16–31/8' qua các năm trước (gộp cửa hàng, theo vùng), chỉ dùng năm < năm đích.
Chấm p15b (học 2013–2014), p16b (học 2013–2015) trên nền kiểu Kaggle p."""
import pickle, numpy as np, pandas as pd
fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]; st = pd.read_csv("data/stores.csv").set_index("store_nbr")
tr = pd.read_csv("data/train.csv", parse_dates=["date"]); tr = tr[tr.family == "SCHOOL AND OFFICE SUPPLIES"]
LS = np.log1p(tr.pivot(index="date", columns="store_nbr", values="sales"))
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
SIERRA = {"Pichincha", "Tungurahua", "Chimborazo", "Cotopaxi", "Imbabura", "Bolivar", "Azuay", "Loja", "Pastaza", "Santo Domingo de los Tsachilas"}
def yr(Y):
    g = lambda a, b: LS.loc[f"{Y}-{a}":f"{Y}-{b}"].mean()
    d = pd.DataFrame({"cur": g("08-02", "08-15"), "mom": g("08-02", "08-15") - g("07-05", "07-18"), "T": g("08-16", "08-31") - g("08-02", "08-15")})
    d["sierra"] = st.loc[d.index, "state"].isin(SIERRA).astype(float).values; d["Y"] = Y; return d
A = pd.concat([yr(Y) for Y in (2013, 2014, 2015, 2016)]); A = A[np.isfinite(A.cur) & (A.cur > 0.5)]
print(A.groupby(["Y", "sierra"]).agg(T=("T", "mean"), mom=("mom", "mean"), n=("T", "size")).round(3).to_string())
def fit(tr_):
    X = np.column_stack([np.ones(len(tr_)), tr_.sierra, tr_.mom, tr_.mom * tr_.sierra]); return np.linalg.lstsq(X, tr_["T"].values, rcond=None)[0]
def pred(b, d): return np.column_stack([np.ones(len(d)), d.sierra, d.mom, d.mom * d.sierra]) @ b
for w, Y in (("p15b", 2015), ("p16b", 2016)):
    b = fit(A[A.Y < Y]); d = yr(Y); lvl = d.cur + pred(b, d)
    f = fr[w][0].reset_index(drop=True); m = f.clean.values; s = (f.family == "SCHOOL AND OFFICE SUPPLIES").values; y = f.ly.values; base = np.maximum(f.p.values, 0)
    stn = f.store_nbr.values; Lh = pd.Series(stn).map(lvl).values
    pbar = pd.Series(np.where(s, base, np.nan)).groupby(stn).transform("mean").values
    x = np.where(s, np.nan_to_num(Lh - pbar), 0); ys = pd.Series(np.where(s, y, np.nan)).groupby(stn).transform("mean").values
    print(w, "hệ số", np.round(b, 3), "| RMSE mức SCHOOL: nền", round(rm(np.nan_to_num(ys - pbar)[s & m]), 4), "mô hình", round(rm(np.nan_to_num(ys - Lh)[s & m]), 4),
          "| Δ λ0,25/0,5/1:", [round(rm((y - np.maximum(base + l * x, 0))[m]) - rm((y - base)[m]), 5) for l in (0.25, 0.5, 1.0)],
          "| TB x", round(x[s & m].mean(), 3), "TB lệch thật", round(np.mean((y - base)[s & m]), 3))
b = fit(A); d = yr(2017) if "2017-08-15" in LS.index.strftime("%Y-%m-%d") else None
print("hệ số dùng cho 2017:", np.round(b, 3))

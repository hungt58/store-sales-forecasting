"""SCHOOL theo mùa tựu trường: mức 16 ngày = mức gần nhất của chuỗi + mức tăng cùng kỳ năm trước (căn 364 ngày giữ thứ).
Chấm trên nền kiểu Kaggle p. Kỳ tương tự kag (16–31/8): p15b, p16b. Kiểm tra thêm: p16a, test (nửa đầu tháng 8), các kỳ khác."""
import pickle, numpy as np, pandas as pd
fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
tr = pd.read_csv("data/train.csv", parse_dates=["date"]); tr = tr[tr.family == "SCHOOL AND OFFICE SUPPLIES"]
P = tr.pivot(index="date", columns="store_nbr", values="sales").reindex(pd.date_range("2013-01-01", "2017-08-15")); LS = np.log1p(P)
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
def mean_l(a, b): return LS.loc[a:b].mean()
def analog(c, k_cur=14, years=(1,)):
    cur = mean_l(c - pd.Timedelta(days=k_cur - 1), c); outs = []
    for yy in years:
        s = pd.Timedelta(days=364 * yy)
        outs.append(mean_l(c + pd.Timedelta(days=1) - s, c + pd.Timedelta(days=16) - s) - mean_l(c - pd.Timedelta(days=k_cur - 1) - s, c - s))
    return cur, pd.concat(outs, axis=1).mean(axis=1)
rows = []
for w in ["p15b", "p16b", "p16a", "test", "p16c", "p17h2", "p17h1", "val1", "val2"]:
    f = fr[w][0].reset_index(drop=True); m = f.clean.values; c = f.date.min() - pd.Timedelta(days=1)
    s = (f.family == "SCHOOL AND OFFICE SUPPLIES").values; y = f.ly.values; base = np.maximum(f.p.values, 0)
    for kc in (7, 14):
        for yrs in ((1,), (1, 2)):
            if c - pd.Timedelta(days=364 * max(yrs) + 20) < pd.Timestamp("2013-01-01"): continue
            cur, a = analog(c, kc, yrs); lvl = (cur + a)
            st = f.store_nbr.values; L_hat = pd.Series(st).map(lvl).values
            pbar = pd.Series(np.where(s, base, np.nan)).groupby(st).transform("mean").values
            x = np.where(s, np.nan_to_num(L_hat - pbar), 0)
            ys = pd.Series(np.where(s, y, np.nan)).groupby(st).transform("mean").values
            u = s & m & ~pd.Series(st).duplicated(keep="first").values  # không dùng
            r = dict(win=w, k_cur=kc, years=len(yrs), lvl_rmse_base=rm(np.nan_to_num(ys - pbar)[s & m]), lvl_rmse_analog=rm(np.nan_to_num(ys - L_hat)[s & m]))
            for lam in (0.25, 0.5, 0.75, 1.0):
                r[f"d{lam}"] = rm((y - np.maximum(base + lam * x, 0))[m]) - rm((y - base)[m])
            rows.append(r)
R = pd.DataFrame(rows); pd.set_option("display.width", 220); print(R.round(5).to_string())

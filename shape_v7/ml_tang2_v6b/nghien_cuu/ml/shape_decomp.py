"""Phân rã HÌNH DẠNG trong chuỗi (đã trừ TB 16 ngày) thành: nhịp thứ (dow), xu hướng trong kỳ (tuyến tính theo h), khuyến mãi (lệch KM trong chuỗi), phần còn lại.
Áp cùng phép chiếu cho (a) hình dạng THẬT r = ly − nền và (b) điều chỉnh V3 OOF. Phép chiếu chỉ dùng lịch + KM của kỳ đích (biết trước).
Đo: tỷ trọng từng thành phần trong sai số hình dạng; mức V3 nắm được từng thành phần; α riêng từng thành phần (LOWO).
Nền: p (kiểu Kaggle). Chạy: python pp/ml/shape_decomp.py"""
import pickle, numpy as np, pandas as pd
fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
W = ["p16c", "p16a", "p16b", "p17h2", "p17h1", "val1", "val2", "test", "p15b"]; KL = ["p16b", "p16c", "p17h1", "p17h2", "p15b"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))

def decompose(v, f):
    """v: vector đã căn giữa theo chuỗi. Trả về dict thành phần (cộng lại = v)."""
    key = [f.store_nbr.values, f.family.values]; out = {}
    dw = pd.Series(v).groupby(key + [f.dow.values]).transform("mean").values
    dw = dw - pd.Series(dw).groupby(key).transform("mean").values; out["dow"] = dw; r = v - dw
    hc = f.h.values - 8.5; num = pd.Series(r * hc).groupby(key).transform("sum").values; den = pd.Series(hc * hc).groupby(key).transform("sum").values
    out["trend"] = num / den * hc; r = r - out["trend"]
    lp = np.log1p(f.onpromotion.values); lp = lp - pd.Series(lp).groupby(key).transform("mean").values
    lp = lp - pd.Series(lp).groupby(key + [f.dow.values]).transform("mean").values * 0  # giữ đơn giản
    num = pd.Series(r * lp).groupby(key).transform("sum").values; den = pd.Series(lp * lp).groupby(key).transform("sum").values
    out["promo"] = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0) * lp; out["rest"] = r - out["promo"]
    return out

D = {}; rows = []
for w in W:
    f = fr[w][0].reset_index(drop=True); m = f.clean.values; base = np.maximum(f.p.values, 0); y = f.ly.values
    key = [f.store_nbr.values, f.family.values]
    t = y - base; t = t - pd.Series(t).groupby(key).transform("mean").values
    a = np.load(f"pp/ml/out/cvadj_old7_9w_{w}.npy")
    T = decompose(t, f); A = decompose(a, f)
    tot = (t[m] ** 2).sum(); r = dict(win=w)
    for c in T:
        r[f"share_{c}"] = (T[c][m] ** 2).sum() / tot
        r[f"cap_{c}"] = 1 - ((T[c] - 0.6 * A[c])[m] ** 2).sum() / (T[c][m] ** 2).sum()     # phần sai số thành phần c được V3 (α0,6) giảm
    rows.append(r); D[w] = dict(y=y[m], base=base[m], A={c: v[m] for c, v in A.items()})
R = pd.DataFrame(rows).set_index("win"); pd.set_option("display.width", 220); print(R.round(4).to_string())

C = ["dow", "trend", "promo", "rest"]
def fit(ws):
    X = np.vstack([np.column_stack([D[w]["A"][c] for c in C]) for w in ws]); y = np.concatenate([D[w]["y"] - D[w]["base"] for w in ws])
    return np.linalg.solve(X.T @ X + 1e-6 * np.eye(len(C)), X.T @ y)
def dl(w, al): d = D[w]; q = d["base"] + sum(al[i] * d["A"][c] for i, c in enumerate(C)); return rm(d["y"] - np.maximum(q, 0)) - rm(d["y"] - d["base"])
print("\nα riêng từng thành phần (học LOWO trên 8 kỳ còn lại):")
res = []
for w in W:
    al = fit([x for x in W if x != w]); res.append(dict(win=w, chung06=dl(w, [0.6] * 4), rieng=dl(w, al), **{f"a_{c}": al[i] for i, c in enumerate(C)}))
Q = pd.DataFrame(res).set_index("win"); print(Q.round(6).to_string())
print("TB mọi kỳ:", Q[["chung06", "rieng"]].mean().round(6).to_dict(), "| kỳ kiểu Kaggle:", Q.loc[KL, ["chung06", "rieng"]].mean().round(6).to_dict())

"""α tối ưu TRONG từng kỳ (dùng nhãn kỳ đó — chỉ để mô tả, không phải dự báo) của hướng hình dạng HFV2_Full4Y/Graph so với nền R_nhom,
và lợi tối đa nếu biết trước α. Dùng để xem hướng có ổn định theo mùa (các kỳ tháng 8) hay không."""
import os, numpy as np, pandas as pd
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest_tron.py"), encoding="utf-8").read(); exec(src[:src.index("TEAM = [")])
TEAM = ["p16a", "val1", "val2", "test"]; rows = []
for t in ["p16c", "p16a", "p16b", "p17h2", "p17h1", "val1", "val2", "test"]:
    d = D[t]; ns = d["fam"] != SCH; sid = (pd.Series(d["store"]).astype(str).values + "|" + d["fam"])[ns]
    sm = lambda v: pd.Series(v).groupby(sid).transform("mean").to_numpy(); M = d["M"].astype(np.float64)[:, ns]; y = d["y"][ns]
    tr = [w for w in train_of(t) if w in TEAM] or ["p16a" if t != "p16a" else "val1"]
    b = predict(fit(tr), t)[ns]; r = dict(ky=t, bat_dau=d["date"], nen_hoc_tu="+".join(tr))
    for n in ["Neural_HFV2_Full4Y_MS3", "Neural_Graph_MS2"]:
        u = M[B.index(n)]; dd = (u - sm(u)) - (b - sm(b)); a = -np.mean(dd * (b - y)) / np.mean(dd ** 2)
        r["alpha_" + n.split("_")[1]] = a; r["loi_toi_da_" + n.split("_")[1]] = (rm(b + a * dd, y) - rm(b, y)) * 1e5
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "alpha_theo_ky.csv"), index=False); print(df.round(3).to_string(index=False))

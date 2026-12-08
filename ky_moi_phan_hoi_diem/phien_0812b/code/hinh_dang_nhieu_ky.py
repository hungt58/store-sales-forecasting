"""Kiểm tra độ bền của hướng 'hình dạng theo ngày' trên NHIỀU cặp kỳ, dùng các nhánh có trong 22 nhánh (có đủ 8 kỳ).
Nền: R_nhom (trộn H2 học tiến) và TB đều 22 nhánh. Hướng d = hình dạng(nhánh) − hình dạng(nền), chỉ ngoài SCHOOL.
α học ở kỳ t (đáy parabol), giữ nguyên áp kỳ t+1; báo thêm 0,5α, 1,5α. Thêm hướng gộp 2 chiều (HFV2_Full4Y + Graph) bằng dạng bậc hai đầy đủ."""
import os, numpy as np, pandas as pd
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest_tron.py"), encoding="utf-8").read(); exec(src[:src.index("TEAM = [")])
TEAM = ["p16a", "val1", "val2", "test"]; PAIRS = [("p16b", "p17h1"), ("p17h1", "val1"), ("val1", "val2"), ("val2", "test")]
BR = ["Neural_HFV2_Full4Y_MS3", "Neural_HFV2_Full4Y_Huber_MS3", "Neural_Graph_MS2", "Neural_HurdleFactor_MS3"]
def prep(t):
    d = D[t]; ns = d["fam"] != SCH; sid = (pd.Series(d["store"]).astype(str).values + "|" + d["fam"])[ns]
    sm = lambda v: pd.Series(v).groupby(sid).transform("mean").to_numpy(); M = d["M"].astype(np.float64)[:, ns]
    tr = train_of(t); trt = [w for w in tr if w in TEAM]
    bases = {"R_nhom": predict(fit(trt), t)[ns], "TB_deu22": M.mean(0)}
    out = {}
    for bn, b in bases.items():
        dirs = {n: (M[B.index(n)] - sm(M[B.index(n)])) - (b - sm(b)) for n in BR}
        out[bn] = (b, dirs)
    return out, d["y"][ns]
cache = {t: prep(t) for t in set(x for p in PAIRS for x in p)}
rows = []
for a, bwin in PAIRS:
    for bn in ("R_nhom", "TB_deu22"):
        (b0, d0), y0 = cache[a][0][bn], cache[a][1]; (b1, d1), y1 = cache[bwin][0][bn], cache[bwin][1]
        base1 = rm(b1, y1)
        for n in BR + ["GOP_HFV2+Graph"]:
            if n.startswith("GOP"):
                ks = ["Neural_HFV2_Full4Y_MS3", "Neural_Graph_MS2"]; Dm = np.vstack([d0[k] for k in ks]); G = Dm @ Dm.T / Dm.shape[1]
                al = -np.linalg.solve(G, Dm @ (b0 - y0) / Dm.shape[1]); D1 = al @ np.vstack([d1[k] for k in ks]); alpha = al.round(3).tolist()
            else:
                al = -np.mean(d0[n] * (b0 - y0)) / np.mean(d0[n] ** 2); D1 = al * d1[n]; alpha = round(float(al), 3)
            rows.append(dict(hoc=a, ap=bwin, nen=bn, huong=n.replace("_MS3", "").replace("_MS2", ""), alpha=str(alpha),
                             d=(rm(b1 + D1, y1) - base1) * 1e5, d_05=(rm(b1 + .5 * D1, y1) - base1) * 1e5, d_15=(rm(b1 + 1.5 * D1, y1) - base1) * 1e5))
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "hinh_dang_nhieu_ky.csv"), index=False)
pv = df.pivot_table(index=["nen", "huong"], columns="ap", values="d")[["p17h1", "val1", "val2", "test"]]
pv["TB"] = pv.mean(1); pv["so_cap_tot"] = (pv[["p17h1", "val1", "val2", "test"]] < 0).sum(1)
s = df.groupby(["nen", "huong"])[["d_05", "d", "d_15"]].mean()
print("Δ RMSLE (1e-5) ở kỳ áp dụng, α học ở kỳ trước rồi giữ nguyên (âm = tốt):"); print(pv.round(1).to_string())
print("\nTB theo hệ số (0,5α / α / 1,5α):"); print(s.round(1).to_string())
print("\nα theo cặp:"); print(df[df.huong.str.contains("HFV2_Full4Y$|GOP")].pivot_table(index=["nen", "huong"], columns="ap", values="alpha", aggfunc="first").to_string())

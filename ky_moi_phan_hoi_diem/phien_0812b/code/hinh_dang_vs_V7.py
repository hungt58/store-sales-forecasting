"""Hướng 'hình dạng theo ngày': d_u(base) = (u − TBchuỗi(u)) − (base − TBchuỗi(base)), chỉ ngoài SCHOOL; giữ mức chuỗi của base.
1) Ngoài mẫu: α học bằng đáy parabol trên val2, giữ nguyên áp test, với 3 nền khác nhau (P lồi, TB đều 59 mô hình, nền mạnh nhất = TB đều + α_P...).
2) Kỳ chấm: d_u(V7) với α học ở val2; đo phần đã nằm trong kho điểm cùng bộ chấm (A) và A+K; ước tính điểm V7 + d."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "huong_moi_ngoai_school.py"), encoding="utf-8").read().split("sm = lambda")[0])
sm = lambda v, w: pd.Series(v).groupby(SID[w]).transform("mean").to_numpy()
shape = lambda v, w: v - sm(v, w)
TOP = ["V21_HFV2_Full4Y", "Neural_HFV2_Full4Y", "Neural_HFV2_Full4Y_Huber", "V21_HFV2_Full4Y_Huber", "Neural_HurdleFactor", "Neural_Graph"]
bases = {"P_loi": P, "TB_deu": {w: A[w].mean(0) for w in A}}
# 3) nền "mạnh": TB đều cộng 2 mô hình mới nhất có α ổn định (V19_StoreDecomp, V20_StoreDecomp_DistH) với α học ở val2
rows = []
for bn, B0 in bases.items():
    for n in TOP + ["GOP_4_HFV2"]:
        if n == "GOP_4_HFV2": u = {w: np.mean([A[w][names.index(k)] for k in TOP[:4]], 0) for w in A}
        else: u = {w: A[w][names.index(n)] for w in A}
        d = {w: shape(u[w], w) - shape(B0[w], w) for w in ("val2", "test", "kag")}
        a = -np.mean(d["val2"] * (B0["val2"] - Y["val2"])) / np.mean(d["val2"] ** 2); b = rm(B0["test"], Y["test"])
        rows.append(dict(nen=bn, huong=n, alpha_val2=a, alpha_test=-np.mean(d["test"] * (B0["test"] - Y["test"])) / np.mean(d["test"] ** 2),
                         nen_test=b, d_test=(rm(B0["test"] + a * d["test"], Y["test"]) - b) * 1e5,
                         d_05=(rm(B0["test"] + .5 * a * d["test"], Y["test"]) - b) * 1e5, d_15=(rm(B0["test"] + 1.5 * a * d["test"], Y["test"]) - b) * 1e5,
                         loi_val2=(rm(B0["val2"] + a * d["val2"], Y["val2"]) - rm(B0["val2"], Y["val2"])) * 1e5))
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "hinh_dang_ngoai_mau.csv"), index=False)
print(df.round(3).to_string(index=False))
# ---- kỳ chấm: so với V7 ----
z = np.load(os.path.expanduser("~/work/logp_cache.npz")); X = dict(zip(z["names"], z["X"].astype(np.float64)))
g = pd.read_csv(os.path.join(OUT, "bang_ghep_diem.csv")); g = g[g.diem.notna()].copy(); g["ten"] = g.tep.str.split("::").str[-1].map(os.path.basename); g = g.drop_duplicates("ten")
v7t = g[g.ten.str.startswith("V7_")].tep.iloc[0]; V7 = X[v7t]; s0 = 0.36474; nsk = NS["kag"]
SIDk = pd.Series(D["kag"]["store"]).astype(str).values + "|" + D["kag"]["fam"]
smk = lambda v: pd.Series(v).groupby(SIDk).transform("mean").to_numpy()
def engine(pool):
    ks = [t for t in pool.tep if t != v7t]; Dm = np.vstack([X[t] - V7 for t in ks]); n = Dm.shape[1]
    b = np.array([(s ** 2 - s0 ** 2 - np.mean(Dm[i] ** 2)) / 2 for i, s in enumerate(pool.set_index("tep").loc[ks].diem)])
    G = Dm @ Dm.T / n; Gi = np.linalg.inv(G + 1e-9 * np.eye(len(G)))
    def f(d):
        c = Gi @ (Dm @ d / n); r = d - c @ Dm; m2 = np.mean(d ** 2)
        return 1 - np.mean(r ** 2) / m2, np.sqrt(max(s0 ** 2 + m2 + 2 * (c @ b), 0)), np.sqrt(np.mean(r ** 2)), float(np.abs(c).sum() * s0 * 5e-6)
    return f
eA = engine(g[g.nguon_diem.str.contains("A:")]); eAK = engine(g)
print("\nKỳ chấm, hướng hình dạng so với V7 (α học ở val2 với nền TB_deu):")
for n in TOP[:4] + ["GOP_4_HFV2"]:
    a = float(df[(df.nen == "TB_deu") & (df.huong == n)].alpha_val2.iloc[0])
    uk = np.zeros(len(V7)); uk[nsk] = (np.mean([A["kag"][names.index(k)] for k in TOP[:4]], 0) if n == "GOP_4_HFV2" else A["kag"][names.index(n)])
    d = np.where(nsk, a * ((uk - smk(np.where(nsk, uk, 0))) - (V7 - smk(V7))), 0.0)
    exA, pA, rA, _ = eA(d); exK, pK, rK, err = eAK(d)
    print(f"  {n:26s} α={a:.3f} rms d={np.sqrt(np.mean(d**2)):.4f} | kho A: giải thích {exA:.2f}, ước tính nếu phần mới vô ích {pA:.5f} | kho A+K: giải thích {exK:.2f}, ước tính {pK:.5f} (±{err:.5f}), rms phần mới {rK:.4f}")

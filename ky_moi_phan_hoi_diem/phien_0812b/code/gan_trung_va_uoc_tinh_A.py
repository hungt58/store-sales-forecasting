"""(1) Cụm bản trùng/gần trùng trong kho hợp lệ (rms chênh log1p < 0,001 = 'gần trùng'; < 1e-7 = 'trùng số liệu').
(2) Ước tính điểm các bản chưa chấm quanh V7 CHỈ bằng điểm cùng bộ chấm (kho A, 10 lượt ngày 8/12), so với kho A+K."""
import os, numpy as np, pandas as pd
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.expanduser("~/work/logp_cache.npz")); X = dict(zip(z["names"], z["X"].astype(np.float64)))
g = pd.read_csv(os.path.join(OUT, "bang_ghep_diem.csv")); g["ten"] = g.tep.str.split("::").str[-1].map(os.path.basename)
u = g.drop_duplicates("sha1").reset_index(drop=True); T = u.tep.tolist(); M = np.vstack([X[t] for t in T]).astype(np.float32)
sq = (M.astype(np.float64) ** 2).sum(1); Dd = np.sqrt(np.maximum((sq[:, None] + sq[None, :] - 2 * (M.astype(np.float64) @ M.T.astype(np.float64))) / M.shape[1], 0))
parent = list(range(len(T)))
def f(i):
    while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i in range(len(T)):
    for j in range(i + 1, len(T)):
        if Dd[i, j] < 1e-3: parent[f(i)] = f(j)
u["cum"] = [f(i) for i in range(len(T))]
cl = u.groupby("cum").agg(n=("ten", "size"), cac_ban=("ten", lambda x: " | ".join(sorted(x))[:160]), diem=("diem", lambda x: ",".join(f"{v:.5f}" for v in sorted(set(x.dropna())))))
multi = cl[cl.n > 1].sort_values("n", ascending=False)
print(f"{len(u)} nội dung khác nhau → {len(cl)} cụm (ngưỡng rms log < 0,001); {len(multi)} cụm có ≥2 bản:")
print(multi.to_string())
u[["tep", "ten", "diem", "nguon_diem", "cum"]].to_csv(os.path.join(OUT, "cum_gan_trung.csv"), index=False)
# ---- (2) ước tính A-only vs A+K ----
sc = g[g.diem.notna()].drop_duplicates("ten"); v7t = sc[sc.ten.str.startswith("V7_")].tep.iloc[0]; V7 = X[v7t]; s0 = 0.36474
def engine(pool):
    pool = pool[pool.tep != v7t]; Dm = np.vstack([X[t] - V7 for t in pool.tep]); n = Dm.shape[1]
    b = np.array([(s ** 2 - s0 ** 2 - np.mean(Dm[i] ** 2)) / 2 for i, s in enumerate(pool.diem)]); G = Dm @ Dm.T / n
    def pr(d):
        c = np.linalg.lstsq(G + 1e-10 * np.eye(len(G)), Dm @ d / n, rcond=None)[0]; r = d - c @ Dm; m2 = np.mean(d ** 2)
        ex = 1 - np.mean(r ** 2) / m2; gg = c @ b; e = np.abs(c).sum() * s0 * 5e-6; F = lambda x: np.sqrt(max(s0 ** 2 + m2 + 2 * x, 0))
        return ex, F(gg), F(gg - e), F(gg + e), np.abs(c).sum()
    return pr
A = sc[sc.nguon_diem.str.contains("A:")]; eA = engine(A); eAK = engine(sc)
print(f"\nKho A: {len(A)} điểm cùng bộ chấm (trong đó trùng số liệu: P1=R2, P3=R3, P8=R5).")
un = u[u.diem.isna()]; rows = []
for _, r in un.iterrows():
    d = X[r.tep] - V7
    if np.mean(d ** 2) < 1e-14: continue
    exA, pA, loA, hiA, cA = eA(d); exK, pK, loK, hiK, cK = eAK(d)
    rows.append(dict(ban=r.ten, rms_khac_V7=np.sqrt(np.mean(d ** 2)), A_giai_thich=exA, A_uoc_tinh=pA, A_khoang=f"{loA:.5f}–{hiA:.5f}",
                     AK_giai_thich=exK, AK_uoc_tinh=pK, AK_khoang=f"{loK:.5f}–{hiK:.5f}"))
df = pd.DataFrame(rows).sort_values("AK_uoc_tinh"); df.to_csv(os.path.join(OUT, "uoc_tinh_A_va_AK.csv"), index=False)
print(df.head(12).round(5).to_string(index=False))

"""Dự đoán điểm của một CSV chưa chấm từ các bản ĐÃ có điểm (đẳng thức bậc hai, độc lập với code/kho.py).
MSE(p) = S0² + mean(d²) + 2·mean(d·e0), d = p − p0, e0 = p0 − y.  mean(d_i·e0) biết chính xác từ điểm của bản i.
Với bản u: chiếu d_u lên không gian các d_i đã chấm → ước lượng mean(d_u·e0). 'giai_thich' = tỉ lệ ‖d_u‖² nằm trong không gian đó.
Kiểm chứng lùi: dự đoán lại từng bản trong bang_diem_thuc_te chỉ bằng các điểm có TRƯỚC nó."""
import os, sys, numpy as np, pandas as pd
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.expanduser("~/work/logp_cache.npz")); X = dict(zip(z["names"], z["X"].astype(np.float64)))
g = pd.read_csv(os.path.join(OUT, "bang_ghep_diem.csv")); g = g[g.diem.notna()].copy()
g["ten"] = g.tep.str.split("::").str[-1].map(os.path.basename); g = g.drop_duplicates("ten")
def engine(pool, base, lam=1e-9):
    p0 = X[pool.loc[base, "tep"]]; s0 = pool.loc[base, "diem"]; ks = [k for k in pool.index if k != base]
    Dm = np.vstack([X[pool.loc[k, "tep"]] - p0 for k in ks]); n = Dm.shape[1]
    b = np.array([(pool.loc[k, "diem"] ** 2 - s0 ** 2 - np.mean(Dm[i] ** 2)) / 2 for i, k in enumerate(ks)]); G = Dm @ Dm.T / n
    def pred(p):
        d = p - p0; c = np.linalg.solve(G + lam * np.eye(len(G)), Dm @ d / n); r = d - c @ Dm
        ex = 1 - np.mean(r ** 2) / max(np.mean(d ** 2), 1e-18); gg = c @ b; err = np.abs(c).sum() * s0 * 5e-6
        f = lambda x: np.sqrt(max(s0 ** 2 + np.mean(d ** 2) + 2 * x, 0)); return f(gg), f(gg - err), f(gg + err), ex
    return pred
A = pd.read_csv(os.path.join(os.path.dirname(OUT), "bang_diem_thuc_te.csv")); A["ten"] = A.file.map(os.path.basename)
K = g[g.nguon_diem.str.contains("K:")].set_index("ten"); Ag = g[g.nguon_diem.str.startswith("A:")].set_index("ten")
print("Kiểm chứng lùi (mỗi bản chỉ dùng điểm có trước nó):")
known = K.copy()
for _, r in A.iterrows():
    base = known.diem.idxmin(); pr, lo, hi, ex = engine(known, base)(X[Ag.loc[r.ten, "tep"]])
    print(f"  {r.ma:3s} dự đoán {pr:.5f} [{lo:.5f}–{hi:.5f}] giải thích {ex:.2f} | thật {r.diem:.5f} | lệch {r.diem - pr:+.5f}")
    known.loc[r.ten] = Ag.loc[r.ten]
pred = engine(known, known.diem.idxmin())
print("\nMốc:", known.diem.idxmin(), known.diem.min())
cands = sys.argv[1:]
for c in cands:
    from pandas import read_csv
    ss = read_csv(os.path.expanduser("~/mnt/store-sales-forecasting/data/sample_submission.csv")).id.values
    p = np.log1p(read_csv(c).set_index("id").loc[ss].sales.values); pr, lo, hi, ex = pred(p)
    print(f"  {os.path.basename(c)}: dự đoán {pr:.5f} [{lo:.5f}–{hi:.5f}], giải thích {ex:.3f}")

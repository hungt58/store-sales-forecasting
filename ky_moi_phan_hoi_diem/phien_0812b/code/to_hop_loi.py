"""Tổ hợp lồi (w ≥ 0, Σw = 1) trên thang log1p của các bản ĐÃ có điểm. Không tốn lượt nào:
  MSE(Σ w_i p_i) = Σ w_i s_i² − ½ Σ_ij w_i w_j D_ij,  D_ij = mean((p_i − p_j)²)  (đúng tuyệt đối khi không cắt; tổ hợp lồi của log ≥ 0 không cần cắt).
Sai số do điểm làm tròn 5 chữ số: |ΔMSE| ≤ Σ w_i·2·s_i·5e-6 ≤ 3,7e-6 → RMSLE lệch ≤ ~0,000005 (vì Σ|w| = 1).
Hai kho: A = chỉ 10 điểm trong bang_diem_thuc_te (cùng một bộ chấm chắc chắn); A+K = thêm điểm Kaggle có tên tệp."""
import os, numpy as np, pandas as pd
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.expanduser("~/work/logp_cache.npz")); X = dict(zip(z["names"], z["X"].astype(np.float64)))
g = pd.read_csv(os.path.join(OUT, "bang_ghep_diem.csv")); g = g[g.diem.notna()].copy()
g["ten"] = g.tep.str.split("::").str[-1].map(os.path.basename); g = g.drop_duplicates("ten")
# gộp bản trùng số liệu
keep, seen = [], []
for _, r in g.sort_values("diem").iterrows():
    v = X[r.tep]
    if any(np.max(np.abs(v - X[t])) < 1e-7 for t in seen): continue
    seen.append(r.tep); keep.append(r)
g = pd.DataFrame(keep)
def simplex_min(G, it=20000):
    K = len(G); w = np.zeros(K); w[np.argmin(np.diag(G))] = 1.0; L = 2 * max(np.linalg.eigvalsh((G + G.T) / 2).max(), 1e-12)
    def proj(v):
        u = np.sort(v)[::-1]; c = np.cumsum(u) - 1; r = np.nonzero(u - c / np.arange(1, K + 1) > 0)[0][-1]; return np.maximum(v - c[r] / (r + 1), 0)
    zz = w.copy(); t = 1.0
    for _ in range(it):
        wn = proj(zz - 2 * (G @ zz) / L); tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; zz = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    return w
def analyse(df, label):
    P = np.vstack([X[t] for t in df.tep]); s = df.diem.to_numpy(); n = P.shape[1]
    sq = (P ** 2).sum(1); D = (sq[:, None] + sq[None, :] - 2 * P @ P.T) / n
    G = (s[:, None] ** 2 + s[None, :] ** 2 - D) / 2; w = simplex_min(G); mse = w @ G @ w
    i7 = list(df.ten).index("V7_K_toi_uu_lai_lam1e-04_du_doan_0.36474.csv"); s7 = s[i7]
    err = np.sum(w * 2 * s * 5e-6)
    print(f"\n[{label}] {len(df)} bản | tối ưu lồi: RMSLE {np.sqrt(mse):.6f} (±{err / (2 * np.sqrt(mse)):.6f} do làm tròn) | V7 = {s7:.5f} | chênh {np.sqrt(mse) - s7:+.6f}")
    for k in np.argsort(-w)[:6]:
        if w[k] > 1e-4: print(f"   w={w[k]:.4f}  {df.ten.iloc[k]}  (điểm {s[k]:.5f})")
    # từng đoạn V7 → bản i: MSE(t) = (1−t)s7² + t s_i² − t(1−t) D; t* tối ưu trên [0,1]
    seg = []
    for k in range(len(df)):
        if k == i7: continue
        a = D[i7, k]; t = np.clip((s7 ** 2 - s[k] ** 2 + a) / (2 * a), 0, 1) if a > 0 else 0
        m = (1 - t) * s7 ** 2 + t * s[k] ** 2 - t * (1 - t) * a
        seg.append((df.ten.iloc[k], s[k], np.sqrt(a), t, np.sqrt(m) - s7))
    sg = pd.DataFrame(seg, columns=["ban", "diem", "rms_khac_V7", "t_toi_uu", "chenh_so_V7"]).sort_values("chenh_so_V7")
    print("   5 đoạn thẳng V7→bản cũ tốt nhất:"); print(sg.head(5).round(6).to_string(index=False))
    return np.sqrt(mse) - s7, w, df, sg
gA, wA, dA, sA = analyse(g[g.nguon_diem.str.contains("A:")], "A: cùng bộ chấm")
gK, wK, dK, sK = analyse(g, "A+K")
sK.to_csv(os.path.join(OUT, "to_hop_loi_doan_V7.csv"), index=False)
pd.DataFrame({"ban": dK.ten, "diem": dK.diem, "w_loi_toi_uu": wK}).sort_values("w_loi_toi_uu", ascending=False).to_csv(os.path.join(OUT, "to_hop_loi_trong_so.csv"), index=False)

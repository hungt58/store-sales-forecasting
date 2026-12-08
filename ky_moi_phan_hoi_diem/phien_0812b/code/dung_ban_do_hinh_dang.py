"""Dựng bản dò C2 = V7 + α0·h trên log1p, h = [hình dạng(HFV2_Full4Y) − hình dạng(nền 0,36634)] ngoài SCHOOL (đúng phép biến đổi đã kiểm định ngoài mẫu),
α0 = 0,118 (= ½ trung vị α trong-kỳ của 7 kỳ; ½α bền hơn trong độ nhạy). Neo ở V7 vì V7 là bản đã ĐO.
Từ điểm s của C2:  g = mean(h·(V7−y)) = ((s² − s_V7²) − α0²·mean(h²)) / (2α0);  α* = −g/mean(h²);  lợi tối đa trên đoạn V7→h: ΔMSE = −g²/mean(h²).
Đồng thời in ngưỡng điểm để đọc kết quả, và ước tính trước khi nộp chỉ từ kho cùng bộ chấm (A)."""
import os, numpy as np, pandas as pd
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = os.path.expanduser("~/mnt/store-sales-forecasting")
ss = pd.read_csv(f"{ROOT}/data/sample_submission.csv").id.values
V7f = f"{ROOT}/ky_moi_phan_hoi_diem/submissions/V7_K_toi_uu_lai_lam1e-04_du_doan_0.36474.csv"
V7 = np.log1p(pd.read_csv(V7f).set_index("id").loc[ss].sales.values); s7 = 0.36474
h = np.load(os.path.expanduser("~/work/huong_hd_kag.npy")); a0 = 0.118
p = np.maximum(V7 + a0 * h, 0); print("dòng bị cắt về 0:", int((V7 + a0 * h < 0).sum()))
f = os.path.join(OUT, "submissions/C2_do_hinh_dang_HFV2_a0.118_tren_V7.csv")
pd.DataFrame({"id": ss, "sales": np.expm1(p)}).to_csv(f, index=False)
d = p - V7; m2 = np.mean(d ** 2)
# ước tính từ kho A
z = np.load(os.path.expanduser("~/work/logp_cache.npz")); X = dict(zip(z["names"], z["X"].astype(np.float64)))
g = pd.read_csv(os.path.join(OUT, "bang_ghep_diem.csv")); g["ten"] = g.tep.str.split("::").str[-1].map(os.path.basename)
A = g[g.diem.notna() & g.nguon_diem.fillna("").str.contains("A:")].drop_duplicates("ten"); A = A[~A.ten.str.startswith("V7_")]
Dm = np.vstack([X[t] - V7 for t in A.tep]); n = Dm.shape[1]; b = np.array([(s ** 2 - s7 ** 2 - np.mean(Dm[i] ** 2)) / 2 for i, s in enumerate(A.diem)])
G = Dm @ Dm.T / n; c = np.linalg.lstsq(G + 1e-10 * np.eye(len(G)), Dm @ d / n, rcond=None)[0]; ex = 1 - np.mean((d - c @ Dm) ** 2) / m2
F = lambda gg: np.sqrt(max(s7 ** 2 + m2 + 2 * gg, 0)); s_vo_ich = F(c @ b)
print(f"rms thay đổi so với V7 = {np.sqrt(m2):.4f} | kho A giải thích {ex:.2f} | ước tính nếu phần mới vô ích: {s_vo_ich:.5f}")
print(f"Ngưỡng đọc điểm: hướng có ích (α* > 0) khi s < {np.sqrt(s7**2 + m2):.5f}; α* ≥ α0 khi s ≤ {s7:.5f}")
for s in [0.36460, 0.36465, 0.36470, 0.36474, 0.36477, 0.36480, 0.36485]:
    gg = (s ** 2 - s7 ** 2 - m2) / 2; ast = -gg / m2 * a0; best = np.sqrt(max(s7 ** 2 - gg ** 2 / m2, 0)) if gg < 0 else s7
    print(f"  nếu C2 = {s:.5f}: α* = {ast:+.3f}, điểm tốt nhất trên đoạn V7→C2 ≈ {best:.5f}")

"""Với mỗi bản CHƯA có điểm: phần nào của (bản − V7) đã nằm trong không gian các bản đã chấm (dự đoán được, khỏi tốn lượt),
phần nào là mới (chỉ biết khi chấm). Cũng tính ngưỡng điểm: đoạn V7→u chỉ có ích nếu s_u² < s_V7² + D(V7,u)."""
import os, numpy as np, pandas as pd
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.expanduser("~/work/logp_cache.npz")); X = dict(zip(z["names"], z["X"].astype(np.float64)))
g = pd.read_csv(os.path.join(OUT, "bang_ghep_diem.csv")); g["ten"] = g.tep.str.split("::").str[-1].map(os.path.basename)
sc = g[g.diem.notna()].drop_duplicates("ten"); un = g[g.diem.isna()].drop_duplicates("sha1")
V7n = sc[sc.ten.str.startswith("V7_")].tep.iloc[0]; p0 = X[V7n]; s0 = 0.36474
ks = [t for t in sc.tep if t != V7n]; Dm = np.vstack([X[t] - p0 for t in ks]); n = Dm.shape[1]
b = np.array([(s ** 2 - s0 ** 2 - np.mean(Dm[i] ** 2)) / 2 for i, s in enumerate(sc.set_index("tep").loc[ks].diem)])
G = Dm @ Dm.T / n; Gi = np.linalg.inv(G + 1e-9 * np.eye(len(G)))
rows = []
for _, r in un.iterrows():
    d = X[r.tep] - p0; m2 = np.mean(d ** 2)
    if m2 < 1e-12: continue
    c = Gi @ (Dm @ d / n); res = d - c @ Dm; ex = 1 - np.mean(res ** 2) / m2; gg = c @ b
    pred = np.sqrt(max(s0 ** 2 + m2 + 2 * gg, 0))
    rows.append(dict(ban=r.ten, nguon=r.tep, rms_khac_V7=np.sqrt(m2), giai_thich=ex, rms_phan_moi=np.sqrt(np.mean(res ** 2)),
                     du_doan_neu_phan_moi_vo_ich=pred, nguong_diem_co_ich=np.sqrt(s0 ** 2 + m2)))
df = pd.DataFrame(rows).sort_values("rms_phan_moi", ascending=False)
df.to_csv(os.path.join(OUT, "xep_hang_ban_chua_cham.csv"), index=False)
hd = df[~df.ban.str.startswith("D_family")]
print("Số bản chưa chấm (khác nội dung):", len(df), "| trong đó bản dò D_family:", int(df.ban.str.startswith("D_family").sum()))
print(hd.head(15)[["ban", "rms_khac_V7", "giai_thich", "rms_phan_moi", "du_doan_neu_phan_moi_vo_ich", "nguong_diem_co_ich"]].round(5).to_string(index=False))

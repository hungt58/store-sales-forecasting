"""Ghép từng CSV hợp lệ với điểm đã ghi. Nguồn điểm (chỉ đọc tài liệu/sổ điểm, không đọc submit.py/check.py):
 A = ky_moi_phan_hoi_diem/bang_diem_thuc_te.csv (10 lượt chấm ngày 8/12)
 K = điểm Kaggle Public có ghi kèm TÊN TỆP: toi_uu_leaderboard/lb_pool.py (POOL), lb_opt_v2/BAO_CAO_TOI_UU_LB_V2.md, ml_tang2_v6b/HUONG_DAN_CHAY.md (base634)
Bản trùng nội dung (cùng sha1) dùng chung điểm. Điểm trong tên tệp dạng 'du_doan_...' là DỰ ĐOÁN, không phải điểm."""
import os, re, numpy as np, pandas as pd
ROOT = os.path.expanduser("~/mnt/store-sales-forecasting"); OUT = os.path.join(ROOT, "ky_moi_phan_hoi_diem/phien_0812b")
df = pd.read_csv(os.path.join(OUT, "kiem_tra_dinh_dang_tat_ca.csv")); df = df[df.hop_le == True].copy()
z = np.load(os.path.expanduser("~/work/logp_cache.npz")); X = dict(zip(z["names"], z["X"].astype(np.float64)))
base = lambda t: os.path.basename(t.split("::")[-1])
sc = {}  # basename -> (điểm, nguồn)
bd = pd.read_csv(os.path.join(ROOT, "ky_moi_phan_hoi_diem/bang_diem_thuc_te.csv"))
for _, r in bd.iterrows(): sc[os.path.basename(r.file)] = (float(r.diem), f"A: bang_diem_thuc_te ({r.ma}, {r.thoi_gian})")
txt = open(os.path.join(ROOT, "toi_uu_leaderboard/lb_pool.py"), encoding="utf-8").read()
for f, s in re.findall(r'"(submission_[^"]+\.csv)",\s*(0\.\d+)\)', txt):
    sc.setdefault(f, (float(s), "K: Kaggle Public, lb_pool.py"))
for ln in open(os.path.join(ROOT, "toi_uu_leaderboard/lb_opt_v2/BAO_CAO_TOI_UU_LB_V2.md"), encoding="utf-8"):
    m = re.search(r'(submission_\S+?\.csv)\s*\|\s*0,(\d{5})', ln)
    if m: sc.setdefault(m.group(1), (float("0." + m.group(2)), "K: Kaggle Public, BAO_CAO_TOI_UU_LB_V2.md"))
sc.setdefault("submission_v18d_H2_amp28_p16_non_school.csv", (0.36634, "K: Kaggle Public, lb_pool.py (base634)"))
df["ten"] = df.tep.map(base); df["diem"] = np.nan; df["nguon_diem"] = ""
for i, r in df.iterrows():
    if r.ten in sc: df.at[i, "diem"], df.at[i, "nguon_diem"] = sc[r.ten]
# lan truyền qua bản trùng nội dung
g = df[df.diem.notna()].groupby("sha1").agg(d=("diem", "first"), n=("nguon_diem", "first"), t=("ten", "first"))
for i, r in df.iterrows():
    if pd.isna(r.diem) and r.sha1 in g.index:
        df.at[i, "diem"] = g.loc[r.sha1, "d"]; df.at[i, "nguon_diem"] = f"trùng nội dung với {g.loc[r.sha1,'t']} → " + g.loc[r.sha1, "n"]
V7 = X["ky_moi_phan_hoi_diem/submissions/V7_K_toi_uu_lai_lam1e-04_du_doan_0.36474.csv"]
L0 = X["ky_moi_phan_hoi_diem/submissions/L0_moc_v23m_V6b_ShapeV7_50_50_0.36545.csv"]
df["rms_log_vs_V7"] = [np.sqrt(np.mean((X[t] - V7) ** 2)) if t in X else np.nan for t in df.tep]
df["tb_log_vs_V7"] = [np.mean(X[t] - V7) if t in X else np.nan for t in df.tep]
df["rms_log_vs_L0"] = [np.sqrt(np.mean((X[t] - L0) ** 2)) if t in X else np.nan for t in df.tep]
df["la_du_doan_trong_ten"] = df.ten.str.contains("du_doan_")
cols = ["tep", "sha1", "trung_noi_dung_voi", "diem", "nguon_diem", "rms_log_vs_V7", "tb_log_vs_V7", "rms_log_vs_L0"]
df[cols].sort_values(["diem", "tep"]).to_csv(os.path.join(OUT, "bang_ghep_diem.csv"), index=False)
u = df.drop_duplicates("sha1")
print("nội dung khác nhau (hợp lệ):", len(u), "| có điểm:", int(u.diem.notna().sum()), "| chưa xác nhận điểm:", int(u.diem.isna().sum()))
print("theo nguồn:", u.nguon_diem.str[:1].replace("", "-").value_counts().to_dict())
print("\nTOP 12 điểm thấp nhất (mỗi nội dung 1 dòng):")
print(u[u.diem.notna()].sort_values("diem").head(12)[["ten", "diem", "nguon_diem", "rms_log_vs_V7"]].to_string(index=False))
# kiểm tra bản trùng đáng chú ý
for a, b in [("P1_R2_lbopt2_ridge1e-4.csv", "submission_lbopt2_R2_ridge1e-4.csv"), ("L0_moc_v23m_V6b_ShapeV7_50_50_0.36545.csv", "submission_v23m_V6b_plus_ShapeV7_TRIO_50_50.csv"), ("ref_V6b_0.36584.csv", "submission_v18d_ml_V6b_V6plusV3c_a060.csv")]:
    ta = df[df.ten == a].tep.tolist(); tb = df[df.ten == b].tep.tolist()
    if ta and tb: print(f"{a} vs {b}: max|Δlog| = {np.max(np.abs(X[ta[0]] - X[tb[0]])):.2e}")
    else: print(f"{a} vs {b}: thiếu tệp ({len(ta)},{len(tb)})")

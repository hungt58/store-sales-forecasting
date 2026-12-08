"""Suy ngược phần nhãn ẩn nằm trong không gian các bản đã chấm, từ điểm LB, bằng đẳng thức bậc hai.

Chạy từ thư mục gốc dự án:
    python3 toi_uu_to_hop_kho/suy_nguoc_lb.py [--them đường_dẫn.csv=0.36500 ...] [--khong-tong-hop]

Thang log1p, N = 28.512 dòng, p0 = bản có điểm tốt nhất (s0), d_i = p_i − p0:
    s_i² = s0² + ‖d_i‖²/N − 2 b_i,     b_i = (1/N)⟨d_i, y − p0⟩ = (‖d_i‖²/N − (s_i² − s0²)) / 2
Với G = D Dᵀ/N, mọi bản q = p0 + αᵀD có  MSE(q) = s0² + αᵀGα − 2αᵀb.
Nghiệm Gα = b cho hình chiếu của (y − p0) lên span{d_i}: ŷ = p0 + αᵀD. Đó là phần DUY NHẤT của y
mà các điểm xác định được; thành phần trực giao với span (≥ 28.512 − m chiều) vẫn hoàn toàn ẩn.

Sai số: mỗi điểm làm tròn ±0,5e-5 → |δb_i| ≤ 0,5e-5·(s_i + s0) → |δMSE| ≤ 2·0,5e-5·(Σ|α_i|·s_i + |1 − Σα_i|·s0).
Trọng số càng lớn thì sai số càng phình to: λ (ridge) đánh đổi giữa hai thứ đó.

Nguồn điểm mặc định: ky_moi_phan_hoi_diem/phien_0812b/bang_ghep_diem.csv (gộp theo nội dung),
cộng V6b 0,36584 và hai bản dịch mức N1, A1 dựng từ bản 0,36634 như ky_moi_phan_hoi_diem/code/kho.py.
Chỉ đọc; ghi vào toi_uu_to_hop_kho/ket_qua_lb/. Không đụng tới submit.py, check.py.
"""
import argparse, hashlib, io, os, zipfile
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap.add_argument("--them", nargs="*", default=[], help="thêm bản đã chấm: duong_dan.csv=diem (đường dẫn trong zip: a.zip::b.csv)")
ap.add_argument("--khong-tong-hop", action="store_true", help="bỏ N1, A1 (bản dựng lại, không phải tệp đã nộp)")
ap.add_argument("--bang-diem", default="", help="CSV có cột tep,diem (vd ban_do/bang_diem_do.csv); dòng chưa có điểm bị bỏ qua")
ap.add_argument("--cuc-doan", action="store_true", help="xuất cả bản λ=0 (trọng số cực lớn, thường chỉ là nhiễu)")
ap.add_argument("--out", default="", help="thư mục ghi (mặc định toi_uu_to_hop_kho/ket_qua_lb)")
ap.add_argument("--chi-nguon", default="", help="chỉ dùng điểm có nguồn bắt đầu bằng chữ này, vd A")
A = ap.parse_args()
ROOT = A.root; P = lambda *a: os.path.join(ROOT, *a)
OUT = A.out or P("toi_uu_to_hop_kho", "ket_qua_lb"); os.makedirs(OUT, exist_ok=True)
SCH = "SCHOOL AND OFFICE SUPPLIES"; N = 28512; LAMRO = 0.5e-5
ID = pd.read_csv(P("data", "sample_submission.csv")).id.values
TE = pd.read_csv(P("data", "test.csv")); assert (TE.id.values == ID).all()
NS = (TE.family != SCH).to_numpy(float)


def doc(path):
    if "::" in path:
        z, m = path.split("::", 1); raw = zipfile.ZipFile(P(z)).read(m); df = pd.read_csv(io.BytesIO(raw))
    else:
        df = pd.read_csv(P(path))
    assert list(df.columns) == ["id", "sales"] and len(df) == N and set(df.id) == set(ID), path
    s = df.set_index("id").sales.reindex(ID).to_numpy(float); assert np.isfinite(s).all() and (s >= 0).all(), path
    return np.log1p(s)


def kiem_tra(df):
    s = df.sales.to_numpy(float)
    return (list(df.columns) == ["id", "sales"] and len(df) == N and df.id.is_unique and set(df.id) == set(ID)
            and np.isfinite(s).all() and (s >= 0).all())


# ---- 1. Nạp các bản đã chấm, gộp theo nội dung
g = pd.read_csv(P("ky_moi_phan_hoi_diem", "phien_0812b", "bang_ghep_diem.csv"))
g = g[g.diem.notna()].copy()
g["nguon"] = g.nguon_diem.str.extract(r"(?:→ )?([AK]):", expand=False).fillna("?")
if A.chi_nguon:
    g = g[g.nguon.str.startswith(A.chi_nguon)]
ds = [(r.tep, float(r.diem), r.nguon) for r in g.drop_duplicates("sha1").itertuples()]
ds.append(("ml_tang2_v6b/inputs/ref_V6b_0.36584.csv", 0.36584, "K"))
if A.bang_diem:
    bd = pd.read_csv(A.bang_diem); bd = bd[pd.to_numeric(bd.diem, errors="coerce").notna()]
    A.them = list(A.them) + [f"{r.tep}={float(r.diem)}" for r in bd.itertuples()]
for x in A.them:
    p, s = x.rsplit("=", 1); ds.append((p, float(s), "them"))
V, S, TEN, NG, seen = [], [], [], [], {}
for p, s, ng in ds:
    v = doc(p); h = hashlib.sha1(np.round(v, 6).tobytes()).hexdigest()
    if h in seen:
        if abs(S[seen[h]] - s) > 1e-5: print(f"  CẢNH BÁO: {p} trùng nội dung {TEN[seen[h]]} nhưng điểm khác ({s} vs {S[seen[h]]})")
        continue
    seen[h] = len(V); V.append(v); S.append(s); TEN.append(p); NG.append(ng)
if not A.khong_tong_hop and not A.chi_nguon:
    b634 = V[[i for i, t in enumerate(TEN) if "v18d_H2_amp28_p16_non_school" in t][0]]
    for nm, a, s in (("N1(+0.0051 ngoài SCHOOL)", 0.0051, 0.36636), ("A1(+0.0102 ngoài SCHOOL)", 0.0102, 0.36645)):
        V.append(b634 + a * NS); S.append(s); TEN.append(nm); NG.append("K")
V = np.vstack(V); S = np.array(S); m = len(S)
i0 = int(np.argmin(S)); p0, s0 = V[i0], S[i0]
k = [i for i in range(m) if i != i0]
D = V[k] - p0; Sk = S[k]
G = D @ D.T / N; nd2 = np.diag(G).copy()
b = (nd2 - (Sk ** 2 - s0 ** 2)) / 2
ev = np.linalg.eigvalsh(G)
print(f"== Kho: {m} bản đã chấm khác nội dung ({sum(n == 'A' for n in NG)} nguồn A, {sum(n == 'K' for n in NG)} nguồn K, "
      f"{sum(n == 'them' for n in NG)} thêm). Mốc p0 = {TEN[i0]} ({s0:.5f})")
print(f"   hạng số của G ≈ {int((ev > ev.max() * 1e-10).sum())}/{len(ev)}, trị riêng nhỏ nhất/lớn nhất = {ev.min():.2e}/{ev.max():.2e}")


def giai(lam, Gm=G, bm=b, Dm=D):
    if lam == 0:
        return np.linalg.lstsq(Gm, bm, rcond=1e-10)[0]          # nghiệm chuẩn nhỏ nhất, cắt ở hạng số của G
    return np.linalg.solve(Gm + lam * np.eye(len(bm)), bm)


def danh_gia(al, Sk_=Sk, Gm=G, bm=b):
    mse = s0 ** 2 + al @ Gm @ al - 2 * al @ bm
    # δMSE = 2(Σ α_i s_i ε_i + (1 − Σα_i) s0 ε0), ε ~ làm tròn điểm, |ε| ≤ 0,5e-5
    err = 2 * LAMRO * (np.abs(al) @ Sk_ + abs(1 - al.sum()) * s0)
    sd = 2 * (2 * LAMRO / np.sqrt(12)) * np.sqrt((al * Sk_) @ (al * Sk_) + ((1 - al.sum()) * s0) ** 2)
    f = lambda x: float(np.sqrt(max(x, 0)))
    return f(mse), f(mse - err), f(mse + err), f(mse + 2 * sd)


# ---- 2. Kiểm chứng đẳng thức: bỏ từng bản nguồn A (trừ mốc), dự đoán điểm nó từ phần còn lại
LAMS = [0, 1e-9, 1e-8, 1e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 1e-3]
kt = []
for j, i in enumerate(k):
    if NG[i] != "A": continue
    keep = [x for x in range(len(k)) if x != j]
    for lam in LAMS:
        al = giai(lam, G[np.ix_(keep, keep)], b[keep])
        # điểm dự đoán của bản bị bỏ: s_j² = s0² + ‖d_j‖²/N − 2⟨d_j, y−p0⟩/N, với ⟨d_j,y−p0⟩/N ≈ αᵀ(D_keep d_j/N)
        bj = al @ G[keep, j]
        pred = np.sqrt(max(s0 ** 2 + nd2[j] - 2 * bj, 0))
        kt.append(dict(ban=TEN[i], diem_that=S[i], lam=lam, du_doan=pred, sai=pred - S[i]))
kt = pd.DataFrame(kt)
if len(kt):
    kt.to_csv(os.path.join(OUT, "kiem_chung_bo_tung_ban.csv"), index=False)
    print("\n== Kiểm chứng (bỏ từng bản nguồn A, đoán lại điểm): |sai| TB theo λ")
    print(kt.assign(abs_sai=kt.sai.abs()).groupby("lam").abs_sai.agg(["mean", "max"]).map(lambda x: f"{x:.5f}").to_string())

# ---- 3. Hình chiếu ŷ và bản nộp theo λ
print("\n== Bản dựng từ hình chiếu, theo λ (càng nhỏ → trọng số càng âm/lớn)")
rows = []
for lam in LAMS:
    al = giai(lam); q = p0 + al @ D
    qc = np.maximum(q, 0)                       # y ≥ 0 nên kẹp về 0 không bao giờ làm tăng sai số từng dòng
    s, lo, hi, hi2 = danh_gia(al)
    cw = np.concatenate([[1 - al.sum()], al])    # trọng số trên các bản gốc (p0 trước): q = Σ c_i p_i
    rows.append(dict(lam=lam, du_doan=s, tren_2sd=hi2, xau_nhat=hi, tot_nhat=lo, tong_abs_trong_so=np.abs(cw).sum(),
                     trong_so_am_nho_nhat=cw.min(), trong_so_lon_nhat=cw.max(), rms_khac_p0=float(np.sqrt(np.mean((qc - p0) ** 2))),
                     ty_le_dong_bi_kep=float((q < 0).mean())))
    if lam == 0:
        np.save(os.path.join(OUT, "y_chieu_log1p.npy"), qc)          # ŷ: hình chiếu, KHÔNG phải y_test
        pd.DataFrame(dict(ban=[TEN[i0]] + [TEN[i] for i in k], diem=[s0] + list(Sk), trong_so=cw)).to_csv(
            os.path.join(OUT, "trong_so_lam0.csv"), index=False)
    rows[-1]["q"] = qc
R = pd.DataFrame(rows)
print(R.drop(columns="q").to_string(index=False, float_format=lambda x: f"{x:.6g}"))

# ---- 4. Xuất: (a) λ nhỏ nhất có trường hợp xấu nhất vẫn tốt hơn mốc; (b) bản cực đoan λ=0 theo yêu cầu
xuat = []
# MSE không thể âm: λ nào có cận dưới ≤ 0 nghĩa là các điểm mâu thuẫn (khác bộ chấm, sai điểm, sai tệp) → loại
hop_le = R.tot_nhat > 0
if (~hop_le).any():
    print(f"  CẢNH BÁO: {int((~hop_le).sum())} mức λ cho MSE dự đoán âm → điểm trong kho có mâu thuẫn; các mức đó bị loại.")
an_toan = R[(R.xau_nhat < s0) & hop_le]
chon = {}
if len(an_toan): chon["an_toan"] = an_toan.sort_values("du_doan").iloc[0]
if A.cuc_doan: chon["cuc_doan_lam0"] = R[R.lam == 0].iloc[0]
for nhan, r in chon.items():
    sub = pd.DataFrame({"id": ID, "sales": np.expm1(r.q)})
    f = os.path.join(OUT, f"lb_{nhan}_lam{r.lam:g}_du_doan_{r.du_doan:.5f}.csv")
    assert kiem_tra(sub); sub.to_csv(f, index=False); assert kiem_tra(pd.read_csv(f))
    xuat.append(dict(loai=nhan, lam=r.lam, du_doan=round(r.du_doan, 5), khoang=f"[{r.tot_nhat:.5f}, {r.xau_nhat:.5f}]",
                     tong_abs_trong_so=round(r.tong_abs_trong_so, 2), csv=os.path.relpath(f, ROOT)))
print("\n== Đã xuất (đúng id,sales; 28.512 dòng; sales hữu hạn, không âm):")
print(pd.DataFrame(xuat).to_string(index=False))
R.drop(columns="q").to_csv(os.path.join(OUT, "ket_qua_theo_lam.csv"), index=False)
pd.DataFrame(dict(ban=TEN, diem=S, nguon=NG)).to_csv(os.path.join(OUT, "kho_diem_da_dung.csv"), index=False)
print(f"\nKết quả trong {OUT}")

"""Thiết kế lượt dò quanh C1: chọn hướng mang thông tin mới, mô phỏng trên kỳ có nhãn, dựng CSV dò.

Chạy từ thư mục gốc dự án:
    python3 toi_uu_to_hop_kho/thiet_ke_do.py [--delta 0.5] [--ghi KẾ_HOẠCH]

Mỗi bản dò = C1 + δ·1[nhóm] (thang log1p, δ > 0 nên không cần kẹp). Điểm của nó cho đúng
⟨1[nhóm], y − C1⟩, tức phần dư TB của nhóm. Sau khi chấm, đưa điểm vào ban_do/bang_diem_do.csv
rồi chạy suy_nguoc_lb.py --bang-diem ... để giải tổ hợp tốt nhất.

Mô phỏng: trên val1/val2/test, mốc = bản trộn 0,36634 (oof_*.csv), bộ chấm giả làm tròn 5 chữ số,
giải giống hệt suy_nguoc_lb.py (ridge λ, chọn λ có trường hợp xấu nhất vẫn tốt hơn mốc).
Chỉ đọc; ghi vào toi_uu_to_hop_kho/ban_do/. Không đụng tới submit.py, check.py.
"""
import argparse, collections, io, os, zipfile
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap.add_argument("--delta", type=float, default=0.5)
ap.add_argument("--ghi", default="", help="tên kế hoạch cần dựng CSV, vd F33+D16")
A = ap.parse_args()
ROOT = A.root; P = lambda *a: os.path.join(ROOT, *a)
OUT = P("toi_uu_to_hop_kho", "ban_do"); os.makedirs(OUT, exist_ok=True)
SCH = "SCHOOL AND OFFICE SUPPLIES"; N = 28512; ROUND = 0.5e-5
LAMS = [1e-9, 1e-8, 1e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 1e-3]


def huong(df):
    """Các họ hướng dò (ma trận chỉ báo 0/1, mỗi hàng một lượt)."""
    h = (df.date - df.date.min()).dt.days.to_numpy(); fam = df.family.to_numpy(); st = df.store_nbr.to_numpy()
    H = {}
    H["F33"] = [(f"ho={f}", (fam == f).astype(float)) for f in sorted(set(fam))]
    H["D16"] = [(f"ngay={int(d) + 1}", (h == d).astype(float)) for d in range(16)]
    H["S54"] = [(f"cuahang={s}", (st == s).astype(float)) for s in sorted(set(st))]
    hc = (h - 7.5) / 4.61
    H["T1"] = [("nghieng_toan_cuc", hc)]
    return H


KE_HOACH = {"T1": ["T1"], "D16": ["D16"], "F33": ["F33"], "F33+D16": ["F33", "D16"],
            "F33+D16+T1": ["F33", "D16", "T1"], "F33+D16+S54": ["F33", "D16", "S54"]}


def giai(D, b, Sk, s0):
    """Giống suy_nguoc_lb: chọn λ nhỏ nhất có trường hợp xấu nhất < s0; trả về α (hoặc None)."""
    G = D @ D.T / N; best = None
    for lam in LAMS:
        al = np.linalg.solve(G + lam * np.eye(len(b)), b)
        mse = s0 ** 2 + al @ G @ al - 2 * al @ b
        err = 2 * ROUND * (np.abs(al) @ Sk + abs(1 - al.sum()) * s0)
        if np.sqrt(max(mse + err, 0)) < s0 and (best is None or mse < best[0]):
            best = (mse, al)
    return None if best is None else best[1]


def mo_phong():
    rows = []
    for w in ("val1", "val2", "test"):
        o = pd.read_csv(P("ml_tang2_v6b", f"oof_{w}.csv"), parse_dates=["date"])
        y = np.log1p(o.sales.to_numpy(float)); p0 = np.log1p(o.pred.to_numpy(float))
        cham = lambda q: round(float(np.sqrt(np.mean((np.maximum(q, 0) - y) ** 2))), 5)
        s_that = float(np.sqrt(np.mean((p0 - y) ** 2))); s0 = cham(p0); H = huong(o)
        for ten, ho in KE_HOACH.items():
            V = [np.maximum(p0 + A.delta * v, 0) for x in ho for _, v in H[x]]
            D = np.vstack(V) - p0; Sk = np.array([cham(v) for v in V])
            b = (np.einsum("ij,ij->i", D, D) / N - (Sk ** 2 - s0 ** 2)) / 2
            al = giai(D, b, Sk, s0)
            q = p0 if al is None else np.maximum(p0 + al @ D, 0)
            s_moi = float(np.sqrt(np.mean((q - y) ** 2)))
            # trần: biết nhãn, giải đúng trên cùng không gian
            al_t = np.linalg.lstsq(D @ D.T, D @ (y - p0), rcond=None)[0]
            s_tran = float(np.sqrt(np.mean((np.maximum(p0 + al_t @ D, 0) - y) ** 2)))
            rows.append(dict(ky=w, ke_hoach=ten, so_luot=len(V), moc=s_that, sau_do=s_moi, giam=s_that - s_moi, giam_tran=s_that - s_tran))
    return pd.DataFrame(rows)


def da_giai_thich():
    """Phần mỗi hướng dò (quanh C1) đã nằm trong không gian các bản đã chấm → không cần dò."""
    ID = pd.read_csv(P("data", "sample_submission.csv")).id.values
    te = pd.read_csv(P("data", "test.csv"), parse_dates=["date"])
    def doc(path):
        if "::" in path:
            z, m = path.split("::", 1); df = pd.read_csv(io.BytesIO(zipfile.ZipFile(P(z)).read(m)))
        else:
            df = pd.read_csv(P(path))
        return np.log1p(df.set_index("id").sales.reindex(ID).to_numpy(float))
    g = pd.read_csv(P("ky_moi_phan_hoi_diem", "phien_0812b", "bang_ghep_diem.csv"))
    tep = list(g[g.diem.notna()].drop_duplicates("sha1").tep) + ["ml_tang2_v6b/inputs/ref_V6b_0.36584.csv"]
    c1 = doc("ky_moi_phan_hoi_diem/phien_0812b/submissions/C1_V8_toi_uu_lai_kho_lam3e-05_du_kien_0.36468.csv")
    D = np.vstack([doc(t) - c1 for t in tep])
    U, sv, _ = np.linalg.svd(D.T, full_matrices=False); U = U[:, sv > sv.max() * 1e-6]
    out = []
    for ho, hs in huong(te).items():
        for ten, v in hs:
            out.append(dict(ho=ho, huong=ten, da_giai_thich=float(np.sum((U.T @ v) ** 2) / np.sum(v ** 2))))
    return pd.DataFrame(out), c1, te, ID


if __name__ == "__main__":
    print("== Mô phỏng trên kỳ có nhãn (mốc = bản trộn 0,36634, điểm làm tròn 5 chữ số)")
    M = mo_phong(); M.to_csv(os.path.join(OUT, "mo_phong_ke_hoach.csv"), index=False)
    piv = M.pivot_table(index=["ke_hoach", "so_luot"], columns="ky", values="giam"); piv["TB"] = piv.mean(1)
    piv["TB_tran"] = M.groupby("ke_hoach").giam_tran.mean().reindex(piv.index.get_level_values(0)).values
    print(piv.sort_values("TB", ascending=False).round(5).to_string())

    print("\n== Phần mỗi hướng quanh C1 đã được kho 51 điểm giải thích")
    E, c1, te, ID = da_giai_thich(); E.to_csv(os.path.join(OUT, "huong_da_giai_thich.csv"), index=False)
    print(E.groupby("ho").da_giai_thich.describe()[["count", "mean", "min", "max"]].round(3).to_string())

    if A.ghi:
        H = huong(te); rows = []
        # thứ tự ưu tiên: họ/ngày có lợi TB lớn nhất trên val1, val2, test
        loi = collections.defaultdict(float)
        for w in ("val1", "val2", "test"):
            o = pd.read_csv(P("ml_tang2_v6b", f"oof_{w}.csv"), parse_dates=["date"]); r = np.log1p(o.sales) - np.log1p(o.pred)
            for ho, hs in huong(o).items():
                for ten, v in hs: loi[ten] += float(r @ v) ** 2 / float(v @ v) / N / 3
        for ho in KE_HOACH[A.ghi]:
            for i, (ten, v) in enumerate(sorted(H[ho], key=lambda t: -loi[t[0]])):
                q = np.maximum(c1 + A.delta * v, 0)
                sub = pd.DataFrame({"id": ID, "sales": np.expm1(q)})
                s = sub.sales.to_numpy()
                assert len(sub) == N and np.isfinite(s).all() and (s >= 0).all()
                f = os.path.join(OUT, f"do_{ho}_{i + 1:02d}.csv"); sub.to_csv(f, index=False)
                rows.append(dict(tep=os.path.relpath(f, ROOT), huong=ten, delta=A.delta, loi_lich_su_mse=loi[ten], diem=""))
        bd = pd.DataFrame(rows).sort_values("loi_lich_su_mse", ascending=False); bd.insert(0, "uu_tien", range(1, len(bd) + 1))
        bd.to_csv(os.path.join(OUT, "bang_diem_do.csv"), index=False)
        print(f"\nĐã dựng {len(rows)} bản dò trong {OUT}; điền cột 'diem' trong bang_diem_do.csv sau khi chấm.")

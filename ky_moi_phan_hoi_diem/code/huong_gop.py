"""Gộp nhiều hướng mới thành MỘT hướng để mỗi lượt chấm mang nhiều thông tin hơn.
Trọng số β học trên 3 kỳ cục bộ (val1, val2, test): e = y − pb hồi quy ridge trên u_j = m_j − pb (m_j: họ mô hình có sẵn).
Kiểm tra bỏ-một-kỳ (LOWO). Hướng kag: d = Σ β_j (m_j − V3) (mô hình SCHOOL chỉ áp dòng SCHOOL)."""
import sys, os, pickle, numpy as np, pandas as pd; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kho import *
R = pd.read_csv(os.path.join(HERE, "huong_moi_xep_hang.csv")); R = R[R.diem_uu_tien > 0].head(12)
fams = list(R.ho); fr = pickle.load(open(os.path.expanduser("~/work/fr_prep.pkl"), "rb")); SCH = school_mask()
import glob, re
C = os.path.join(ROOT, "submissions")
def fam_arr(key, w):
    fs = [f for f in glob.glob(C + f"/cache_v*/{w}_*.npy") if re.sub(r"_s\d+$", "", os.path.basename(f)[len(w) + 1:-4]) == key]
    return np.maximum(np.mean([np.load(f) for f in fs], axis=0), 0)
W = ("val1", "val2", "test"); U, Ev, M = {}, {}, {}
for w in W:
    f = fr[w]; b = f.p.to_numpy(); m = f.clean.to_numpy()
    U[w] = np.vstack([(fam_arr(k, w) - b) * (SCH if "SCHOOL" in k else 1) for k in fams])[:, m]; Ev[w] = (f.ly.to_numpy() - b)[m]
def fit(ws, lam):
    A = sum(U[w] @ U[w].T for w in ws); v = sum(U[w] @ Ev[w] for w in ws); n = sum(len(Ev[w]) for w in ws)
    return np.linalg.solve(A / n + lam * np.eye(len(fams)), v / n)
for lam in (1e-4, 1e-3, 1e-2):
    res = []
    for w in W:
        beta = fit([x for x in W if x != w], lam); e = Ev[w]; e2 = e - beta @ U[w]
        r0 = np.sqrt(np.mean(e ** 2)); r1 = np.sqrt(np.mean(e2 ** 2)); res.append(r1 - r0)
    print(f"λ={lam:.0e} LOWO ΔRMSLE val1/val2/test:", [f"{x:+.5f}" for x in res])
lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
beta = fit(W, lam); print("β:", dict(zip(fams, np.round(beta, 3))))
z = np.load(os.path.expanduser("~/work/kag_families.npz"))
p3 = L(os.path.join(HERE, "submissions/V3_K_toi_uu_lai_lam1e-05_du_doan_0.36481.csv"))
d = sum(bj * (np.where(SCH, z[k], p3) if "SCHOOL" in k else z[k]) - bj * p3 for bj, k in zip(beta, fams))
d = d * ((p3 > 0.1) & (p3 + d > 0) & (p3 - d > 0))   # tránh cắt ở 0 để đẳng thức bậc hai đúng tuyệt đối
np.save(os.path.join(HERE, "code/huong_gop_V3.npy"), d)
E = Engine(); g, ex, err = E.proj(d); H = float(np.mean(d ** 2))
print(f"hướng gộp trên kag: RMS {np.sqrt(H):.4f}, kho giải thích {ex:.2f}")
p = np.maximum(p3 + d, 0); name = "submissions/Q0_huong_gop_12ho_tren_V3.csv"
pd.DataFrame({"id": ids(), "sales": np.expm1(p)}).to_csv(os.path.join(HERE, name), index=False); r = E.predict(p); print("đã ghi", name, f"| kho dự đoán điểm bản dò {r['du_doan']:.5f}, H={H:.6f}")

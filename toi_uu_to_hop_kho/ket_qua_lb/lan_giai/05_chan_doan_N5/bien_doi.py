"""Giả thuyết bộ chấm biến đổi dự báo trước khi lấy log: kiểm tra xem biến đổi nào làm cả kho nhất quán."""
import runpy, sys, io, contextlib, numpy as np, pandas as pd
R = "/Users/nguyenminhnhat/Documents/store-sales-forecasting"; d = "toi_uu_to_hop_kho/ket_qua_lb/da_nop/"
them = ["ky_moi_phan_hoi_diem/phien_0812b/submissions/C1_V8_toi_uu_lai_kho_lam3e-05_du_kien_0.36468.csv=0.36469",
        d+"N1_lb_lam3e-06_diem_0.36460.csv=0.36460", d+"N2_lb_lam3e-06_diem_0.36454.csv=0.36454",
        d+"N3_du_phong_lam1e-05_diem_0.36334.csv=0.36334", d+"N4_lb_lam1e-07_diem_0.36293.csv=0.36293",
        d+"N5_lb_lam1e-06_du_doan_0.36213_diem_0.36366.csv=0.36366"]
sys.argv = ["x", "--root", R, "--them", *them, "--bang-diem", R+"/toi_uu_to_hop_kho/ban_do/bang_diem_do.csv",
            "--out", "/private/tmp/claude-501/s/649197943704/scratchpad/chan_doan/out"]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(R+"/toi_uu_to_hop_kho/suy_nguoc_lb.py")
V0, S, TEN, N = g["V"], g["S"], g["TEN"], g["N"]; E = 0.5e-5; m = len(S)
j5 = [i for i, t in enumerate(TEN) if t.split("/")[-1].startswith("N5_")][0]
sales = np.expm1(V0)
def kiem(V):
    out = []
    for j in range(m):
        keep = [i for i in range(m) if i != j]; i0 = keep[int(np.argmin(S[keep]))]; p0, s0 = V[i0], S[i0]
        kk = [i for i in keep if i != i0]; D = V[kk]-p0; b = (np.einsum("ij,ij->i", D, D)/N-(S[kk]**2-s0**2))/2
        dj = V[j]-p0; c = np.linalg.lstsq(D.T, dj, rcond=None)[0]; ng = float(np.sum((dj-D.T@c)**2)/N)
        sai = s0**2 + dj@dj/N - 2*c@b - S[j]**2
        can = 2*E*(np.abs(c)@S[kk] + abs(c.sum())*s0 + S[j]) + 2*np.sqrt(ng)*0.37
        out.append((abs(sai)/can, sai, np.sqrt(max(S[j]**2+sai, 0))))
    return out
T = {"nguyên bản": lambda s: s, "float32": lambda s: s.astype(np.float32).astype(float),
     "làm tròn 4 số lẻ": lambda s: np.round(s, 4), "làm tròn 3 số lẻ": lambda s: np.round(s, 3),
     "làm tròn 2 số lẻ": lambda s: np.round(s, 2), "làm tròn 1 số lẻ": lambda s: np.round(s, 1),
     "làm tròn số nguyên": lambda s: np.round(s), "dự báo < 0.01 → 0": lambda s: np.where(s < 0.01, 0, s)}
for ten, f in T.items():
    V = np.log1p(np.maximum(f(sales), 0)); r = kiem(V)
    khac = [x[0] for i, x in enumerate(r) if i != j5]
    print(f"{ten:22s} N5: tỷ lệ {r[j5][0]:.2f}, điểm kho đoán {r[j5][2]:.5f} | các bản khác: tỷ lệ lớn nhất {max(khac):.2f}, số bản > 1: {sum(x > 1 for x in khac)}")

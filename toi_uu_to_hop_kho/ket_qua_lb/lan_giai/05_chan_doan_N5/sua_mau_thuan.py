"""Tìm điểm mâu thuẫn: với mỗi bản j, đoán điểm từ phần còn lại kèm cận làm tròn chặt; |sai| > cận ⇒ mâu thuẫn."""
import runpy, sys, io, contextlib, numpy as np, pandas as pd
R = "/Users/nguyenminhnhat/Documents/store-sales-forecasting"; d = "toi_uu_to_hop_kho/ket_qua_lb/da_nop/"
them = ["ky_moi_phan_hoi_diem/phien_0812b/submissions/C1_V8_toi_uu_lai_kho_lam3e-05_du_kien_0.36468.csv=0.36469",
        d+"N1_lb_lam3e-06_diem_0.36460.csv=0.36460", d+"N2_lb_lam3e-06_diem_0.36454.csv=0.36454",
        d+"N3_du_phong_lam1e-05_diem_0.36334.csv=0.36334", d+"N4_lb_lam1e-07_du_doan_0.36293_diem_0.36324.csv=0.36324",
        d+"N5_lb_lam1e-06_du_doan_0.36213_diem_0.36366.csv=0.36366"]
sys.argv = ["x", "--root", R, "--them", *them, "--bang-diem", R+"/toi_uu_to_hop_kho/ban_do/bang_diem_do.csv",
            "--out", "/private/tmp/claude-501/s/649197943704/scratchpad/chan_doan/out"]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(R+"/toi_uu_to_hop_kho/suy_nguoc_lb.py")
V, S, TEN, NG, N = g["V"], g["S"], g["TEN"], g["NG"], g["N"]; E = 0.5e-5; m = len(S)
TEN = [t.split("/")[-1][:58] for t in TEN]
def loo(j, keep):
    i0 = keep[int(np.argmin(S[keep]))]; p0, s0 = V[i0], S[i0]; kk = [i for i in keep if i != i0]
    D = V[kk]-p0; G = D@D.T/N; b = (np.diag(G)-(S[kk]**2-s0**2))/2; dj = V[j]-p0; gj = D@dj/N
    # phần dj nằm ngoài span(D): nếu lớn thì không kiểm được
    c = np.linalg.lstsq(D.T, dj, rcond=None)[0]; ngoai = float(np.sum((dj - D.T@c)**2)/N)
    best = None
    for al in [c] + [np.linalg.solve(G+l*np.eye(len(b)), b)@np.zeros(0) if False else None for l in []]:
        pass
    # dj ≈ Σ c_i d_i ⇒ ⟨dj,y−p0⟩/N ≈ cᵀb ; sai số làm tròn: |δ(cᵀb)| ≤ E(Σ|c_i|s_i + |Σc|s0)
    mse = s0**2 + dj@dj/N - 2*c@b; bd = 2*E*(np.abs(c)@S[kk] + abs(c.sum())*s0)
    sai = mse - S[j]**2; tol = bd + 2*E*S[j]
    return sai, tol, ngoai, np.abs(c).sum()
rows = []
for j in range(m):
    keep = [i for i in range(m) if i != j]; sai, tol, ngoai, l1 = loo(j, keep)
    rows.append(dict(j=j, ban=TEN[j], nguon=NG[j], diem=S[j], ngoai_span=ngoai, l1=l1, sai_mse=sai, can=tol, ty_le=abs(sai)/tol))
r = pd.DataFrame(rows)
kiem = r[r.ngoai_span < 1e-12]
print(f"{len(kiem)}/{m} bản nằm trong span của phần còn lại (kiểm được). Mâu thuẫn (|sai| > cận):")
print(kiem.sort_values("ty_le", ascending=False).head(15)[["ban","nguon","diem","l1","sai_mse","can","ty_le"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
r.to_csv("/private/tmp/claude-501/s/649197943704/scratchpad/chan_doan/mau_thuan_sua.csv", index=False)

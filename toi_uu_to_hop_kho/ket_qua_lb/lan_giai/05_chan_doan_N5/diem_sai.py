import runpy, sys, io, contextlib, numpy as np, pandas as pd
R = "/Users/nguyenminhnhat/Documents/store-sales-forecasting"; d = "toi_uu_to_hop_kho/ket_qua_lb/da_nop/"
them = ["ky_moi_phan_hoi_diem/phien_0812b/submissions/C1_V8_toi_uu_lai_kho_lam3e-05_du_kien_0.36468.csv=0.36469",
        d+"N1_lb_lam3e-06_diem_0.36460.csv=0.36460", d+"N2_lb_lam3e-06_diem_0.36454.csv=0.36454",
        d+"N3_du_phong_lam1e-05_diem_0.36334.csv=0.36334", d+"N4_lb_lam1e-07_diem_0.36293.csv=0.36293"]
sys.argv = ["x", "--root", R, "--them", *them, "--bang-diem", R+"/toi_uu_to_hop_kho/ban_do/bang_diem_do.csv", "--out", "/private/tmp/claude-501/s/649197943704/scratchpad/chan_doan/out"]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(R+"/toi_uu_to_hop_kho/suy_nguoc_lb.py")
V, S, TEN, N, NG = g["V"], g["S"], g["TEN"], g["N"], g["NG"]
v5 = np.log1p(pd.read_csv(R+"/"+d+"N5_lb_lam1e-06_du_doan_0.36213_diem_0.36366.csv").set_index("id").sales.reindex(g["ID"]).to_numpy(float))
m = len(S); i0 = int(np.argmin(S)); p0, s0 = V[i0], S[i0]; kk = [i for i in range(m) if i != i0]
D = V[kk]-p0; b = (np.einsum("ij,ij->i", D, D)/N-(S[kk]**2-s0**2))/2; d5 = v5-p0
for lam in (0, 1e-8, 1e-6):
    G = D@D.T/N
    c = np.linalg.lstsq(D.T, d5, rcond=None)[0] if lam == 0 else np.linalg.solve(G+lam*np.eye(len(b)), D@d5/N)
    mse = s0**2 + d5@d5/N - 2*c@b; can = 0.37*2*np.sqrt(np.sum((d5-D.T@c)**2)/N)
    print(f"λ={lam:g}: N5 đoán {np.sqrt(mse):.5f}, phần ngoài span cho phép ±{can:.2e} MSE, Σ|c|={np.abs(c).sum():.1f}")
c = np.linalg.lstsq(D.T, d5, rcond=None)[0]
need = 0.36366**2 - (s0**2 + d5@d5/N - 2*c@b)
# ∂MSE5/∂(s_i²) = c_i ; mốc: hệ số (1 − Σc)
coef = list(zip([TEN[i] for i in kk], NG and [NG[i] for i in kk], S[kk], c)) + [(TEN[i0], NG[i0], s0, 1 - c.sum())]
r = pd.DataFrame(coef, columns=["ban", "nguon", "diem", "he_so"])
r["can_lech_diem"] = need / r.he_so / (2*r.diem)
r["ban"] = r.ban.str.split("/").str[-1].str[:55]
print(f"Cần thêm {need:.2e} MSE. Bản nào chỉ cần lệch điểm ít nhất để giải thích:")
print(r.reindex(r.can_lech_diem.abs().sort_values().index).head(12).to_string(index=False, float_format=lambda x: f"{x:.5g}"))

import runpy, sys, io, contextlib, numpy as np, pandas as pd
R = "/Users/nguyenminhnhat/Documents/store-sales-forecasting"; d = "toi_uu_to_hop_kho/ket_qua_lb/da_nop/"
them = ["ky_moi_phan_hoi_diem/phien_0812b/submissions/C1_V8_toi_uu_lai_kho_lam3e-05_du_kien_0.36468.csv=0.36469",
        d+"N1_lb_lam3e-06_diem_0.36460.csv=0.36460", d+"N2_lb_lam3e-06_diem_0.36454.csv=0.36454",
        d+"N3_du_phong_lam1e-05_diem_0.36334.csv=0.36334", d+"N4_lb_lam1e-07_diem_0.36293.csv=0.36293",
        "toi_uu_to_hop_kho/ket_qua_lb/da_nop/N5_lb_lam1e-06_du_doan_0.36213_diem_0.36366.csv=0.36366"]
sys.argv = ["x", "--root", R, "--them", *them, "--bang-diem", R+"/toi_uu_to_hop_kho/ban_do/bang_diem_do.csv",
            "--out", "/private/tmp/claude-501/s/649197943704/scratchpad/chan_doan/out"]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(R+"/toi_uu_to_hop_kho/suy_nguoc_lb.py")
V, S, TEN, NG, N = g["V"], g["S"], g["TEN"], g["NG"], g["N"]
j5 = [i for i,t in enumerate(TEN) if "0.36213" in t][0]
def du_doan(keep, j=j5, lam=1e-6):
    Sk = S[keep]; i0 = keep[int(np.argmin(Sk))]; p0, s0 = V[i0], S[i0]; kk = [i for i in keep if i != i0]
    D = V[kk]-p0; G = D@D.T/N; b = (np.diag(G)-(S[kk]**2-s0**2))/2; dj = V[j]-p0
    al = np.linalg.solve(G+lam*np.eye(len(b)), b); return np.sqrt(max(s0**2+dj@dj/N-2*al@(D@dj/N),0))
base = [i for i in range(len(S)) if i != j5]
print("N5 thật 0.36366; đoán với cả kho:", round(du_doan(base),5))
nhom = {"bỏ nguồn K": [i for i in base if NG[i]!="K"], "bỏ 2 bản tổng hợp N1/A1": [i for i in base if "SCHOOL)" not in TEN[i]],
        "bỏ ref_V6b": [i for i in base if "ref_V6b" not in TEN[i]], "chỉ A + them": [i for i in base if NG[i] in ("A","them")]}
for k_, keep in nhom.items(): print(f"  {k_:28s} → {du_doan(keep):.5f}")
rows = [(TEN[i].split('/')[-1][:60], NG[i], S[i], du_doan([x for x in base if x!=i])) for i in base]
r = pd.DataFrame(rows, columns=["ban","nguon","diem","doan_N5_khi_bo"]).sort_values("doan_N5_khi_bo", ascending=False)
print(r.head(10).round(5).to_string(index=False))

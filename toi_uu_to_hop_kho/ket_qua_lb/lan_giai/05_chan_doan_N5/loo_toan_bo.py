import runpy, sys, numpy as np, pandas as pd
R = "/Users/nguyenminhnhat/Documents/store-sales-forecasting"
d = "toi_uu_to_hop_kho/ket_qua_lb/da_nop/"
them = [f"ky_moi_phan_hoi_diem/phien_0812b/submissions/C1_V8_toi_uu_lai_kho_lam3e-05_du_kien_0.36468.csv=0.36469",
        d+"N1_lb_lam3e-06_diem_0.36460.csv=0.36460", d+"N2_lb_lam3e-06_diem_0.36454.csv=0.36454",
        d+"N3_du_phong_lam1e-05_diem_0.36334.csv=0.36334", d+"N4_lb_lam1e-07_diem_0.36293.csv=0.36293"]
if len(sys.argv) > 1: them.append(sys.argv[1])
sys.argv = ["x", "--root", R, "--them", *them, "--bang-diem", R+"/toi_uu_to_hop_kho/ban_do/bang_diem_do.csv",
            "--out", "/private/tmp/claude-501/s/649197943704/scratchpad/chan_doan/out"]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(R+"/toi_uu_to_hop_kho/suy_nguoc_lb.py")
V, S, TEN, NG, N = g["V"], g["S"], g["TEN"], g["NG"], g["N"]
m = len(S); print("kho:", m, "bản")
# LOO đầy đủ: với mỗi bản j (kể cả mốc), dùng p0 = bản tốt nhất trong phần còn lại
rows = []
for j in range(m):
    keep = [i for i in range(m) if i != j]; Sk = S[keep]; i0 = keep[int(np.argmin(Sk))]
    p0, s0 = V[i0], S[i0]; kk = [i for i in keep if i != i0]
    D = V[kk] - p0; G = D @ D.T / N; b = (np.diag(G) - (S[kk]**2 - s0**2)) / 2
    dj = V[j] - p0; gj = D @ dj / N
    for lam in (1e-7, 1e-6, 1e-5, 1e-4):
        al = np.linalg.solve(G + lam*np.eye(len(b)), b)
        pred = np.sqrt(max(s0**2 + dj@dj/N - 2*al@gj, 0))
        # phần của d_j nằm ngoài span(D) → không đoán được
        rows.append(dict(ban=TEN[j].split("/")[-1][:55], nguon=NG[j], diem=S[j], lam=lam, du_doan=pred, sai=pred-S[j]))
k = pd.DataFrame(rows); k["abs"] = k.sai.abs()
print(k.groupby(["nguon","lam"])["abs"].agg(["mean","max"]).round(5).to_string())
print("\nTệ nhất ở λ=1e-6:"); print(k[k.lam==1e-6].sort_values("abs").tail(12)[["ban","nguon","diem","du_doan","sai"]].round(5).to_string(index=False))

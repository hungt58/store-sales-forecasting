"""NGHIÊN CỨU TỐI ƯU THEO LEADERBOARD (theo cho phép của giáo viên) — KHÔNG phải kiểm định độc lập.
Chỉ dùng điểm Public của các bản ĐÃ nộp; không tạo bản nộp dò. MSE(Σw p) = Σ w_i s_i² − ½ wᵀDw (Σw = 1), D_ij = TB (p_i − p_j)² (trên toàn bộ dòng test).
Tối ưu có ràng buộc: cận trọng số, ridge kéo về E1."""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, "/home/claude/work/combo"); from lb_pool import POOL, load
POOL["E4"] = ("/mnt/user-data/outputs/combo_subs/submission_combo_E4_avg_V6b_W2_schV23.csv", 0.36577)
L, S, ss = load(); KS = [k for k in L if k != "E1"]
P = np.vstack([L[k] for k in KS]); s2 = np.array([S[k] for k in KS])
G = P @ P.T / P.shape[1]; dg = np.diag(G); D = dg[:, None] + dg[None, :] - 2 * G
w0 = np.zeros(len(KS)); w0[KS.index("V6b")] = 0.5; w0[KS.index("W1")] = 0.5
def score(w): return float(np.sqrt(w @ s2 - 0.5 * w @ D @ w))
print("Kiểm tra: E1 dự đoán", round(score(w0), 5), "(thật 0,36565)")
rows = []
for lo in (0.0, -0.5, -1.0):
    for lam in (1e-3, 1e-4, 1e-5, 1e-6):
        f = lambda w: 1e4 * (w @ s2 - 0.5 * w @ D @ w + lam * np.sum((w - w0) ** 2)); g = lambda w: 1e4 * (s2 - D @ w + 2 * lam * (w - w0))
        r = minimize(f, w0, jac=g, bounds=[(lo, 1.5)] * len(KS), constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, method="SLSQP", options={"ftol": 1e-15, "maxiter": 2000})
        w = r.x; sa = np.abs(w).sum()
        rows.append(dict(min_w=lo, lam=lam, score=round(score(w), 5), sum_abs_w=round(sa, 2), err_round=round(sa * 5e-6, 6), n_nonzero=int((np.abs(w) > 0.01).sum()),
                         top={KS[i]: round(w[i], 2) for i in np.argsort(-np.abs(w))[:6]}))
        np.save(f"w_lo{lo}_lam{lam:g}.npy", w)
R = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140); print(R.to_string(index=False))
pd.Series(KS).to_csv("ks.csv", index=False)

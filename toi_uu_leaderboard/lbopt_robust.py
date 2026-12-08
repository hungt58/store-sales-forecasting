"""Tối ưu theo LB, ROBUST với sai số làm tròn 5 chữ số: điểm thật s_i ∈ [s_i ± 5e-6] → MSE thật lệch tối đa Σ|w_i|·2·s_i·5e-6.
Mục tiêu = MSE dự đoán + (trường hợp xấu nhất của làm tròn) → tương đương phạt L1. Tách w = u − v (u, v ≥ 0)."""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, "/home/claude/work/combo"); from lb_pool import POOL, load
POOL["E4"] = ("/mnt/user-data/outputs/combo_subs/submission_combo_E4_avg_V6b_W2_schV23.csv", 0.36577)
L, S, ss = load(); KS = [k for k in L if k != "E1"]; n = len(KS)
P = np.vstack([L[k] for k in KS]); s = np.sqrt(np.array([S[k] for k in KS])); s2 = s ** 2
G = P @ P.T / P.shape[1]; dg = np.diag(G); D = dg[:, None] + dg[None, :] - 2 * G
c = 2 * s * 5e-6
w0 = np.zeros(n); w0[KS.index("V6b")] = 0.5; w0[KS.index("W1")] = 0.5
for kappa in (1.0, 2.0, 4.0):     # 1 = đúng trường hợp xấu nhất; >1 = thận trọng hơn
    def f(z):
        u, v = z[:n], z[n:]; w = u - v; return 1e4 * (w @ s2 - 0.5 * w @ D @ w + kappa * c @ (u + v))
    def g(z):
        u, v = z[:n], z[n:]; w = u - v; gw = s2 - D @ w; return 1e4 * np.r_[gw + kappa * c, -gw + kappa * c]
    z0 = np.r_[np.maximum(w0, 0), np.maximum(-w0, 0)]
    r = minimize(f, z0, jac=g, bounds=[(0, 1.5)] * n + [(0, 0.5)] * n, constraints={"type": "eq", "fun": lambda z: (z[:n] - z[n:]).sum() - 1},
                 method="SLSQP", options={"ftol": 1e-15, "maxiter": 3000})
    w = r.x[:n] - r.x[n:]; m = w @ s2 - 0.5 * w @ D @ w; sa = np.abs(w).sum()
    worst = np.sqrt(m + c @ np.abs(w)); best = np.sqrt(max(m - c @ np.abs(w), 0))
    print(f"κ={kappa}: dự đoán {np.sqrt(m):.5f} (khoảng do làm tròn {best:.5f}–{worst:.5f}) | Σ|w| {sa:.2f} | số w≠0: {(np.abs(w) > 0.005).sum()} | "
          f"{ {KS[i]: round(w[i], 3) for i in np.argsort(-np.abs(w))[:7]} }")
    np.save(f"w_robust_k{kappa}.npy", w)

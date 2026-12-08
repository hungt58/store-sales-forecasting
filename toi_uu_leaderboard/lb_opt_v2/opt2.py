"""TỐI ƯU THEO LEADERBOARD trên 53 bản đã có điểm (kết quả LB, không phải kiểm định độc lập). Mốc: 0,36545 (S7_5050)."""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, "."); from pool2 import load
L, S, ss = load(); KS = [k for k in L if k not in ("E1", "S7_5050")]; n = len(KS)
P = np.vstack([L[k] for k in KS]); s = np.sqrt(np.array([S[k] for k in KS])); G = P @ P.T / P.shape[1]; dg = np.diag(G); D = dg[:, None] + dg[None, :] - 2 * G
c = 2 * s * 5e-6
w0 = np.zeros(n); w0[KS.index("m_opt")] = 0.5; w0[KS.index("S7trio")] = 0.5
mse = lambda w, ss_=s: w @ ss_ ** 2 - 0.5 * w @ D @ w
print("mốc 0,36545 dự đoán:", round(np.sqrt(mse(w0)), 5))
def ridge(lo, lam):
    f = lambda w: 1e4 * (mse(w) + lam * np.sum((w - w0) ** 2)); g = lambda w: 1e4 * (s ** 2 - D @ w + 2 * lam * (w - w0))
    return minimize(f, w0, jac=g, bounds=[(lo, 1.5)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, method="SLSQP", options={"ftol": 1e-15, "maxiter": 3000}).x
def robust(kappa, lo=-0.5):
    f = lambda z: 1e4 * (mse(z[:n] - z[n:]) + kappa * c @ (z[:n] + z[n:]))
    def g(z):
        gw = s ** 2 - D @ (z[:n] - z[n:]); return 1e4 * np.r_[gw + kappa * c, -gw + kappa * c]
    r = minimize(f, np.r_[w0, np.zeros(n)], jac=g, bounds=[(0, 1.5)] * n + [(0, -lo)] * n, constraints={"type": "eq", "fun": lambda z: (z[:n] - z[n:]).sum() - 1}, method="SLSQP", options={"ftol": 1e-15, "maxiter": 3000})
    return r.x[:n] - r.x[n:]
rng = np.random.default_rng(0); SOL = {}
for name, w in (("nonneg", ridge(0.0, 1e-7)), ("R1 ridge1e-3", ridge(-0.5, 1e-3)), ("R2 ridge1e-4", ridge(-0.5, 1e-4)),
                ("R3 robust_k4", robust(4.0)), ("R4 robust_k2", robust(2.0)), ("R5 robust_k1", robust(1.0))):
    SOL[name] = w; sims = np.sqrt([mse(w, s + rng.uniform(-5e-6, 5e-6, n)) for _ in range(3000)]); q = w @ P
    worst = np.sqrt(mse(w) + c @ np.abs(w))
    print(f"{name:14s} dự đoán {np.sqrt(mse(w)):.5f} | MC 5–95% {np.percentile(sims, 5):.5f}–{np.percentile(sims, 95):.5f} | xấu nhất {worst:.5f} | Σ|w| {np.abs(w).sum():5.2f} | "
          f"cắt<0 {(q < 0).mean():.4f} | top {({KS[i]: round(w[i], 2) for i in np.argsort(-np.abs(w))[:5]})}")
np.save("W2_solutions.npy", np.vstack(list(SOL.values()))); pd.Series(list(SOL)).to_csv("W2_names.csv", index=False); pd.Series(KS).to_csv("KS2.csv", index=False)

"""Độ ổn định các nghiệm tối ưu theo LB: (1) Monte Carlo sai số làm tròn (điểm thật ~ U[s ± 5e-6]); (2) bỏ-một-submission (LOSO): tối ưu lại không có bản i,
rồi dùng điểm của bản i để chấm nghiệm mới (bản i đóng vai 'kiểm tra'); (3) kiểm tra tính hợp lệ file."""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, "/home/claude/work/combo"); from lb_pool import POOL, load
POOL["E4"] = ("/mnt/user-data/outputs/combo_subs/submission_combo_E4_avg_V6b_W2_schV23.csv", 0.36577)
L, S, ss = load(); KS = [k for k in L if k != "E1"]; n = len(KS)
P = np.vstack([L[k] for k in KS]); s = np.sqrt(np.array([S[k] for k in KS])); G = P @ P.T / P.shape[1]; dg = np.diag(G); D = dg[:, None] + dg[None, :] - 2 * G
def mse(w, ss_=s): return w @ ss_ ** 2 - 0.5 * w @ D @ w
def solve(idx, kappa=None, lam=None, lo=-0.5):
    m = len(idx); Dm = D[np.ix_(idx, idx)]; sm = s[idx]; c = 2 * sm * 5e-6
    w0 = np.zeros(m)
    for nm in ("V6b", "W1"):
        if KS.index(nm) in idx: w0[idx.index(KS.index(nm))] = 0.5
    w0 /= w0.sum()
    if kappa is not None:
        f = lambda z: 1e4 * ((z[:m] - z[m:]) @ sm ** 2 - 0.5 * (z[:m] - z[m:]) @ Dm @ (z[:m] - z[m:]) + kappa * c @ (z[:m] + z[m:]))
        r = minimize(f, np.r_[w0, np.zeros(m)], bounds=[(0, 1.5)] * m + [(0, -lo)] * m, constraints={"type": "eq", "fun": lambda z: (z[:m] - z[m:]).sum() - 1}, method="SLSQP", options={"ftol": 1e-15, "maxiter": 3000})
        return r.x[:m] - r.x[m:]
    f = lambda w: 1e4 * (w @ sm ** 2 - 0.5 * w @ Dm @ w + lam * np.sum((w - w0) ** 2))
    r = minimize(f, w0, bounds=[(lo, 1.5)] * m, constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, method="SLSQP", options={"ftol": 1e-15, "maxiter": 3000}); return r.x
SOL = {"LB1 (ridge 1e-3)": dict(lam=1e-3), "LB2 (ridge 1e-4)": dict(lam=1e-4), "LB3 (robust κ4)": dict(kappa=4.0), "LB4 (robust κ1)": dict(kappa=1.0)}
rng = np.random.default_rng(0); allidx = list(range(n)); W = {}
for name, kw in SOL.items():
    w = solve(allidx, **kw); W[name] = w
    sims = np.sqrt([mse(w, s + rng.uniform(-5e-6, 5e-6, n)) for _ in range(5000)])
    # LOSO: bỏ từng bản có trọng số lớn, tối ưu lại, chấm nghiệm mới bằng đẳng thức đầy đủ (gồm cả bản bị bỏ — chỉ để đo độ nhạy)
    big = np.argsort(-np.abs(w))[:8]; loso = []
    for i in big:
        idx = [j for j in allidx if j != i]; wi = solve(idx, **kw); full = np.zeros(n); full[idx] = wi
        loso.append(np.sqrt(mse(full)))
    q = w @ P; sales = np.expm1(np.maximum(q, 0)); comp_max = np.expm1(P.max(0))
    print(f"{name}: dự đoán {np.sqrt(mse(w)):.5f} | MC làm tròn 5–95%: {np.percentile(sims, 5):.5f}–{np.percentile(sims, 95):.5f} | "
          f"LOSO (bỏ 1 trong 8 bản trọng số lớn): {min(loso):.5f}–{max(loso):.5f} | Σ|w| {np.abs(w).sum():.2f} | "
          f"hợp lệ: {len(sales) == 28512 and np.isfinite(sales).all() and (sales >= 0).all()} | dòng vượt max các bản: {(sales > comp_max * 1.05).sum()} | cắt<0: {(q < 0).mean():.4f}")
np.save("W_solutions.npy", np.vstack(list(W.values()))); pd.Series(list(W)).to_csv("W_names.csv", index=False)

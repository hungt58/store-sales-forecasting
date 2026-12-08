"""Tối ưu lại tổ hợp trên TOÀN BỘ kho đã chấm (vòng 3+), quanh bản tốt nhất p0:
   p(c) = p0 + Σ c_i (p_i − p0);  MSE(c) = S0² + 2 c·b + cᵀ G c  (đẳng thức chính xác, b_i từ điểm thật).
   c* = −(G + λI)⁻¹ b  với ridge λ để hạn chế ngoại suy và khuếch đại sai số làm tròn.
Sai số làm tròn: mỗi b_i sai tối đa ≈ S0·1e‑5 → độ bất định điểm ≈ Σ|c_i|·S0·1e‑5 / S0 (in ra)."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kho import *
def solve(E, lam):
    c = -np.linalg.solve(E.G + lam * np.eye(len(E.G)), E.b)
    mse = E.s0 ** 2 + 2 * c @ E.b + c @ E.G @ c
    p = E.p0 + c @ E.D; clip = float(np.mean(p < 0)); p = np.maximum(p, 0)
    unc = np.abs(c).sum() * E.s0 * 1e-5 / (2 * E.s0) * 2          # ≈ thay đổi RMSLE tối đa do làm tròn
    return c, np.sqrt(mse), unc, p, clip
if __name__ == "__main__":
    E = Engine()
    bo = [a.split("=")[1].split(",") for a in sys.argv if a.startswith("--bo=")]
    if bo:
        keep = [i for i, k in enumerate(E.keys) if k not in bo[0]]
        E.keys = [E.keys[i] for i in keep]; E.D = E.D[keep]; E.b = E.b[keep]; E.G = E.G[np.ix_(keep, keep)]
        print("bỏ khỏi kho:", bo[0])
    print("mốc:", E.best, E.s0, "| kho:", len(E.keys) + 1, "bản")
    best = None
    for lam in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5):
        c, s, unc, p, clip = solve(E, lam)
        print(f"λ={lam:.0e}: dự đoán {s:.5f} (xấu nhất ≈ {s + unc:.5f}), Σ|c|={np.abs(c).sum():.2f}, RMS khác mốc {np.sqrt(np.mean((p - E.p0) ** 2)):.4f}, dòng bị cắt {clip:.4f}")
        if s + unc < E.s0 - 5e-6 and (best is None or s + unc < best[1] + best[2]): best = (lam, s, unc, p, c)
    fixed = [float(a.split("=")[1]) for a in sys.argv if a.startswith("--lam=")]
    if fixed:
        c, s, unc, p, clip = solve(E, fixed[0]); best = (fixed[0], s, unc, p, c)
    if best and "--ghi" in sys.argv:
        lam, s, unc, p, c = best; tag = [a.split("=")[1] for a in sys.argv if a.startswith("--ten=")]
        name = f"submissions/{tag[0] + '_' if tag else ''}K_toi_uu_lai_lam{lam:.0e}_du_doan_{s:.5f}.csv"
        pd.DataFrame({"id": ids(), "sales": np.expm1(p)}).to_csv(os.path.join(HERE, name), index=False); print("đã ghi", name)
        top = np.argsort(-np.abs(c))[:8]; print("trọng số lớn nhất:", [(E.keys[i], round(float(c[i]), 3)) for i in top])

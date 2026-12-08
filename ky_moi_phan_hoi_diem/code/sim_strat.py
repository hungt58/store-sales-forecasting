"""So sánh 2 chiến lược dùng phản hồi điểm trên BỘ CHẤM GIẢ dựng từ các kỳ có nhãn.
Bộ chấm giả: trả RMSLE toàn kỳ, làm tròn 5 chữ số. Hướng điều chỉnh tính KHÔNG dùng nhãn kỳ được chấm.
A = dò hướng có cấu trúc: MSE(a) = MSE0 + 2 a·g + a'Ha, H biết trước -> mỗi hướng 1 lượt cho g_i, rồi giải a* = -H^-1 g.
B = hộp đen tổng quát (Hooke-Jeeves pattern search) trên cùng 3 tham số, không dùng cấu trúc bậc hai."""
import pickle, numpy as np, pandas as pd
from exp_lib import *
fr = pickle.load(open("fr_prep.pkl", "rb"))
def dirs(f, w):
    i = ORDER.index(w); tr = [fr[x][fr[x].clean] for x in ORDER[:i] if x not in SKIP_TRAIN]
    nz = (f.p > 0.1).to_numpy().astype(float)
    d_level = nz
    d_tilt = ((f.h - 8.5) / 7.5).to_numpy() * nz * (f.family != SCH).to_numpy()
    prm = cat_fit("pj")(tr); d_promo = cat_apply("pj", 1.0)(f, prm) - f.p.to_numpy()
    return np.vstack([d_level, d_tilt, d_promo])
def grader(f):
    y = f.ly.to_numpy(); m = f.clean.to_numpy()
    def g(p): return round(float(np.sqrt(np.mean((y[m] - np.maximum(p[m], 0)) ** 2))), 5)
    return g
def strat_A(p0, D, g, delta):
    s0 = g(p0); hist = [s0]; n = len(p0); H = D @ D.T / n; gi = np.zeros(len(D))
    for i in range(len(D)):
        s = g(p0 + delta[i] * D[i]); hist.append(min(hist[-1], s))
        gi[i] = ((s ** 2 - s0 ** 2) - delta[i] ** 2 * H[i, i]) / (2 * delta[i])
    a = -np.linalg.solve(H, gi); s = g(p0 + a @ D); hist.append(min(hist[-1], s)); return hist, a
def strat_B(p0, D, g, step, K):
    x = np.zeros(len(D)); best = g(p0); hist = [best]; st = np.array(step, float)
    while len(hist) <= K:
        improved = False
        for i in range(len(D)):
            for sgn in (1, -1):
                if len(hist) > K: break
                xn = x.copy(); xn[i] += sgn * st[i]; s = g(p0 + xn @ D); hist.append(min(hist[-1], s))
                if s < best: best, x, improved = s, xn, True; break
        if not improved: st /= 2
    return hist[:K + 1], x
rows = []
for w in ["p16b", "p17h1", "val1", "val2", "test"]:
    f = fr[w]; p0 = f.p.to_numpy(); D = dirs(f, w); g = grader(f); m = f.clean.to_numpy()
    hA, a = strat_A(p0, D, g, delta=[0.01, 0.01, 1.0]); K = len(hA) - 1
    hB, xb = strat_B(p0, D, g, step=[0.01, 0.01, 0.5], K=12)
    # trần lý thuyết: biết đúng nhãn
    e = (p0 - f.ly.to_numpy())[m]; Dm = D[:, m]; H = Dm @ Dm.T / m.sum(); gg = Dm @ e / m.sum(); aopt = -np.linalg.solve(H, gg)
    rows.append(dict(ky=w, nen=hA[0], A_sau_4_luot=hA[-1], a_A=np.round(a, 4).tolist(), a_dung=np.round(aopt, 4).tolist(),
                     B_sau_4=hB[4], B_sau_8=hB[8], B_sau_12=hB[12], B_a=np.round(xb, 4).tolist()))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("sim_strat.csv", index=False)

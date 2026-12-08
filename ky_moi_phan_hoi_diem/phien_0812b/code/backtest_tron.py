"""Đánh giá tiến theo thời gian (strict forward) các cách trộn 22 nhánh nền, trong log1p.
Mỗi kỳ đích chỉ học trọng số từ các kỳ có nhãn ĐỨNG TRƯỚC nó (bỏ p17h2 khỏi tập học vì bất thường).
R_nhom = đại diện cách trộn của nhóm (H2: toàn cục ngoài SCHOOL → co theo họ → chỉnh theo khoảng h 1–4/5–16; prior 60% neural/40% GBDT),
         học trên đúng tập kỳ nhóm dùng {p16a, val1, val2, test} nhưng chỉ phần đứng trước kỳ đích. (Bản 0,36634 còn cộng d28; ở đây chỉ so phần trộn.)
R_tatca = cùng công thức, học trên mọi kỳ trước (trọng số đều).
N1 = R + trọng số theo độ mới của kỳ học (nửa đời 1 kỳ).  N1b: nửa đời 2 kỳ.
N2 = 0,8·R + 0,2·trung vị 22 nhánh (giả thuyết đặt trước; 0,1 và 0,3 chỉ là độ nhạy).
N3 = R với co theo họ mạnh hơn (λ_họ ×3).  N3b: yếu hơn (×1/3)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from du_lieu_cua_so import load, B, WINS
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = load(); SCH = "SCHOOL AND OFFICE SUPPLIES"; K = len(B)
NEU = np.array([b.startswith("Neural_") for b in B]); PRIOR = np.where(NEU, 0.60 / NEU.sum(), 0.40 / (~NEU).sum())
HB = ((1, 4), (5, 16)); LG, LF, LH, LS = 0.038, 0.038, 0.038, 0.0015
# thống kê đủ theo (kỳ, họ, khoảng h)
ST = {}
for w in WINS:
    d = D[w]; M = d["M"].astype(np.float64); y = d["y"]
    for f in np.unique(d["fam"]):
        for bi, (lo, hi) in enumerate(HB):
            m = (d["fam"] == f) & (d["h"] >= lo) & (d["h"] <= hi); X = M[:, m]; yy = y[m]
            ST[(w, f, bi)] = (X @ X.T, X @ yy, float(yy @ yy), int(m.sum()))
def simplex_qp(A, b, prior, lam, it=3000):
    """min w'Aw - 2b'w + lam||w-prior||^2, w>=0, sum w = 1 (projected gradient)."""
    H = A + lam * np.eye(K); g0 = b + lam * prior; L = 2 * np.linalg.eigvalsh(H).max(); w = prior.copy()
    def proj(v):
        u = np.sort(v)[::-1]; c = np.cumsum(u) - 1; r = np.nonzero(u - c / np.arange(1, K + 1) > 0)[0][-1]; return np.maximum(v - c[r] / (r + 1), 0)
    z = w.copy(); t = 1.0
    for _ in range(it):
        wn = proj(z - 2 * (H @ z - g0) / L); tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; z = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    return w
def agg(keys, rw):
    A = np.zeros((K, K)); b = np.zeros(K); n = 0.0
    for k in keys:
        a, bb, _, nn = ST[k]; r = rw[k[0]]; A += r * a; b += r * bb; n += r * nn
    return A / n, b / n
def fit(train, rw=None, lf=LF):
    rw = rw or {w: 1.0 for w in train}; fams = sorted(set(k[1] for k in ST))
    ns = [k for k in ST if k[0] in train and k[1] != SCH]
    wg = simplex_qp(*agg(ns, rw), PRIOR, LG)
    wf = {f: simplex_qp(*agg([k for k in ST if k[0] in train and k[1] == f], rw), wg, LS if f == SCH else lf) for f in fams}
    wh = {bi: simplex_qp(*agg([k for k in ns if k[2] == bi], rw), wg, LH) for bi in range(len(HB))}
    return wg, wf, wh
def predict(F, w):
    wg, wf, wh = F; d = D[w]; M = d["M"].astype(np.float64); out = np.zeros(M.shape[1])
    for f in np.unique(d["fam"]):
        fm = d["fam"] == f
        if f == SCH: out[fm] = wf[f] @ M[:, fm]; continue
        for bi, (lo, hi) in enumerate(HB):
            m = fm & (d["h"] >= lo) & (d["h"] <= hi); ww = np.clip(wf[f] + wh[bi] - wg, 0, None); out[m] = (ww / ww.sum()) @ M[:, m]
    return np.maximum(out, 0)
rm = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))
TARGETS = ["p16b", "p17h1", "val1", "val2", "test"]
def train_of(t): return [w for w in WINS[:WINS.index(t)] if w != "p17h2"]
def recency(train, hl): n = len(train); return {w: 0.5 ** ((n - 1 - i) / hl) for i, w in enumerate(train)}
TEAM = ["p16a", "val1", "val2", "test"]
rows = []; preds = {}
for t in TARGETS:
    tr = train_of(t); trt = [w for w in tr if w in TEAM]; y = D[t]["y"]; med = np.median(D[t]["M"], 0)
    pT = predict(fit(trt), t); pA = predict(fit(tr), t); p1 = predict(fit(tr, recency(tr, 1)), t)
    P = {"R_nhom": pT, "R_tatca": pA, "N1_moi_hl1": p1, "N1c_moi_hl0.5": predict(fit(tr, recency(tr, 0.5)), t), "N1b_moi_hl2": predict(fit(tr, recency(tr, 2)), t),
         "N2_R_nhom+trungvi0.2": 0.8 * pT + 0.2 * med, "N2b_R_nhom+trungvi0.1": 0.9 * pT + 0.1 * med,
         "N12_moi_hl1+trungvi0.2": 0.8 * p1 + 0.2 * med, "N3_co_ho_x3(R_nhom)": predict(fit(trt, lf=LF * 3), t), "TB_deu_22": D[t]["M"].mean(0)}
    for k, p in P.items(): rows.append(dict(ky=t, hoc_tu="+".join(tr), cach=k, rmsle=rm(p, y)))
    preds[t] = P; print(t, "học R_nhom từ", trt, "| học N1 từ", tr, flush=True)
REF = "R_nhom"
df = pd.DataFrame(rows); piv = df.pivot(index="cach", columns="ky", values="rmsle")[TARGETS]
dl = (piv.sub(piv.loc[REF], axis=1) * 1e5).round(1); dl["TB_Δ(1e-5)"] = dl[TARGETS].mean(1).round(1); dl["so_ky_tot_hon"] = (dl[TARGETS] < 0).sum(1)
piv["TB"] = piv[TARGETS].mean(1)
piv.round(5).to_csv(os.path.join(OUT, "backtest_rmsle_tuyet_doi.csv")); dl.to_csv(os.path.join(OUT, "backtest_chenh_so_voi_R_nhom.csv"))
print(piv.round(5).to_string()); print("\nΔ so với R_nhom (1e-5, âm = tốt hơn):"); print(dl.to_string())
np.savez(os.path.expanduser("~/work/bt_preds.npz"), preds=np.array(preds, dtype=object))

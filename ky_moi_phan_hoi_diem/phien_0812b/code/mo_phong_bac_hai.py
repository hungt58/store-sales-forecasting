"""Mô phỏng gợi ý 'tổ hợp lồi trên log1p + dạng bậc hai' trên các cửa sổ 16 ngày có dự báo ngoài mẫu.
Bộ chấm giả = RMSLE toàn cửa sổ, làm tròn 5 chữ số. Thành phần (mọi thứ học tiến theo thời gian, không dùng nhãn kỳ đích):
 C0 mốc  = trộn H2 R_nhom (như backtest_tron.py)
 C1/C2/C3 = giữ MỨC từng chuỗi của C0, thay HÌNH DẠNG theo ngày bằng hình dạng của TB nhánh neural / TB nhánh GBDT / trung vị 22 nhánh
 C4      = trộn R_tatca (học trên mọi kỳ trước)
Ba chiến lược, cùng ngân sách K lượt; kết quả = điểm cao nhất ĐO ĐƯỢC (đã làm tròn) trong các lượt, báo điểm THẬT (chưa làm tròn).
 Q: chấm C0..C4 (5 lượt) → MSE(w)=wᵀGw, G_ij=(s_i²+s_j²−D_ij)/2, D tính tại chỗ không cần nhãn → giải đơn hình → lượt 6 nộp nghiệm.
 Lưới: C0 và ½C0+½Ck (k=1..4), lượt 6: ⅓C0 + ⅓ hai thành phần tốt nhất; K=12 thêm các mức ¼, ¾.
 Từng hướng: tại điểm tốt nhất, dời trọng số sang Ck bước 0,5 (rồi 0,25, 0,125…), nhận nếu điểm đo giảm.
Sau đó GIỮ NGUYÊN trọng số, áp sang cửa sổ độc lập kế tiếp và chấm lại."""
import os, itertools, numpy as np, pandas as pd
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest_tron.py"), encoding="utf-8").read(); exec(src[:src.index("TEAM = [")])
TEAM = ["p16a", "val1", "val2", "test"]; NEUi = NEU
def comps(t):
    tr = train_of(t); trt = [w for w in tr if w in TEAM]; d = D[t]; M = d["M"].astype(np.float64)
    c0 = predict(fit(trt), t); c4 = predict(fit(tr), t)
    sid = pd.Series(d["store"]).astype(str) + "|" + pd.Series(d["fam"])
    smean = lambda v: pd.Series(v).groupby(sid.values).transform("mean").to_numpy()
    lvl = smean(c0); shp = lambda v: np.maximum(lvl + (v - smean(v)), 0)
    C = np.vstack([c0, shp(M[NEUi].mean(0)), shp(M[~NEUi].mean(0)), shp(np.median(M, 0)), c4]); return C, d["y"]
def score(C, y, w): p = w @ C; return float(np.sqrt(np.mean((p - y) ** 2)))
def simplex(G, it=20000):
    K = len(G); w = np.zeros(K); w[np.argmin(np.diag(G))] = 1; L = 2 * max(np.linalg.eigvalsh((G + G.T) / 2).max(), 1e-12); z = w.copy(); t = 1.0
    def proj(v):
        u = np.sort(v)[::-1]; c = np.cumsum(u) - 1; r = np.nonzero(u - c / np.arange(1, K + 1) > 0)[0][-1]; return np.maximum(v - c[r] / (r + 1), 0)
    for _ in range(it):
        wn = proj(z - 2 * (G @ z) / L); tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; z = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    return w
def run(C, y, K):
    m = len(C); E = np.eye(m); oracle = lambda w: round(score(C, y, w), 5); log = []
    def ask(w):
        if len(log) < K: log.append((w.copy(), oracle(w)))
    out = {}
    # Q
    log = []
    for k in range(m): ask(E[k])
    n = C.shape[1]; sq = (C ** 2).sum(1); Dm = (sq[:, None] + sq[None, :] - 2 * C @ C.T) / n
    s = np.array([v for _, v in log]); G = (s[:, None] ** 2 + s[None, :] ** 2 - Dm) / 2; wq = simplex(G); pred = np.sqrt(max(wq @ G @ wq, 0)); ask(wq)
    # các lượt dư (K>6): tinh chỉnh quanh nghiệm bằng các điểm trên đoạn mốc→nghiệm (không cần thiết nhưng cho công bằng)
    for a in (0.5, 1.5, 0.75, 1.25, 0.9, 1.1):
        v = np.clip(E[0] + a * (wq - E[0]), 0, None); ask(v / v.sum())
    out["Q"] = (log[:], pred)
    # Lưới
    log = []; ask(E[0])
    for k in range(1, m): ask(0.5 * E[0] + 0.5 * E[k])
    best2 = sorted(range(1, m), key=lambda k: log[k][1])[:2]; ask((E[0] + E[best2[0]] + E[best2[1]]) / 3)
    for a in (0.25, 0.75):
        for k in range(1, m): ask((1 - a) * E[0] + a * E[k])
    out["Luoi"] = (log[:], None)
    # Từng hướng
    log = []; ask(E[0]); x = E[0].copy(); fx = log[-1][1]; step = 0.5
    while len(log) < K:
        for k in range(1, m):
            if len(log) >= K: break
            v = (1 - step) * x + step * E[k]; ask(v)
            if log[-1][1] < fx: x, fx = v, log[-1][1]
        step /= 2
    out["Tung_huong"] = (log[:], None)
    return out
PAIRS = [("p16b", "p17h1"), ("p17h1", "val1"), ("val1", "val2"), ("val2", "test")]
cache = {t: comps(t) for t in set(itertools.chain(*PAIRS))}
rows = []
for a, b in PAIRS:
    Ca, ya = cache[a]; Cb, yb = cache[b]; m0a = score(Ca, ya, np.eye(5)[0]); m0b = score(Cb, yb, np.eye(5)[0])
    for K in (6, 12):
        res = run(Ca, ya, K)
        for strat, (log, pred) in res.items():
            used = log[:K]; i = int(np.argmin([v for _, v in used])); w = used[i][0]
            if strat == "Q" and K == 6: w = used[-1][0] if used[-1][1] <= min(v for _, v in used) else w
            ta = score(Ca, ya, w); tb = score(Cb, yb, w)
            rows.append(dict(ky_hoc=a, ky_doc_lap=b, K=K, chien_luoc=strat, luot_dung=len(used), luot_dat_tot_nhat=i + 1,
                             moc_ky_hoc=m0a, ung_vien_ky_hoc=ta, chenh_ky_hoc=ta - m0a, du_doan_Q=pred if strat == "Q" else np.nan,
                             moc_doc_lap=m0b, ung_vien_doc_lap=tb, chenh_doc_lap=tb - m0b, w=np.round(w, 3).tolist()))
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "mo_phong_bac_hai.csv"), index=False)
show = df.copy()
for c in ["chenh_ky_hoc", "chenh_doc_lap"]: show[c] = (show[c] * 1e5).round(1)
print("Chênh lệch đơn vị 1e-5 (âm = tốt hơn mốc). Điểm thật, chưa làm tròn.")
print(show[["ky_hoc", "ky_doc_lap", "K", "chien_luoc", "luot_dat_tot_nhat", "moc_ky_hoc", "ung_vien_ky_hoc", "chenh_ky_hoc", "du_doan_Q", "chenh_doc_lap", "w"]].round(5).to_string(index=False))
print("\nTB chênh theo chiến lược:"); print(show.groupby(["K", "chien_luoc"])[["chenh_ky_hoc", "chenh_doc_lap"]].mean().round(1).to_string())

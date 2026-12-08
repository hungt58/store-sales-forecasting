"""So sánh 5 cách chọn tổ hợp trên thang log1p với cùng ngân sách lượt chấm, trên cửa sổ 16 ngày có dự báo ngoài mẫu.
Thành phần (giống mo_phong_bac_hai.py): C0 mốc R_nhom; C1–C3 thay hình dạng theo ngày (neural / GBDT / trung vị); C4 R_tatca.
Bộ chấm giả làm tròn 5 chữ số (và 4 chữ số để đo độ nhạy). Trọng số chọn ở kỳ học, GIỮ NGUYÊN chấm kỳ độc lập kế tiếp.
 Tron_deu   : 1 lượt, w = 1/5 mỗi thành phần.
 Nghich_diem: chấm 5 thành phần (5 lượt) → w ∝ 1/s_i² (lượt 6).
 Bac_hai    : chấm 5 thành phần → nghiệm đơn hình của wᵀGw, G_ij=(s_i²+s_j²−D_ij)/2 (lượt 6).
 Luoi, Tung_huong: như mo_phong_bac_hai.py (6 lượt).
Độ nhạy: dời nghiệm bậc hai về/qua mốc với hệ số 0,5 và 1,5."""
import os, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, "mo_phong_bac_hai.py"), encoding="utf-8").read()
exec(src[:src.index("def run(")])
PAIRS = [("p16b", "p17h1"), ("p17h1", "val1"), ("val1", "val2"), ("val2", "test")]
cache = {t: comps(t) for t in set(x for p in PAIRS for x in p)}
def strategies(C, y, nd):
    m = len(C); E = np.eye(m); orc = lambda w: round(score(C, y, w), nd); out = {}
    out["Tron_deu"] = ([(np.full(m, 1 / m), orc(np.full(m, 1 / m)))], None)
    s = np.array([orc(E[k]) for k in range(m)]); base = [(E[k], s[k]) for k in range(m)]
    w = 1 / s ** 2; w /= w.sum(); out["Nghich_diem"] = (base + [(w, orc(w))], None)
    n = C.shape[1]; sq = (C ** 2).sum(1); Dm = (sq[:, None] + sq[None, :] - 2 * C @ C.T) / n
    G = (s[:, None] ** 2 + s[None, :] ** 2 - Dm) / 2; wq = simplex(G); out["Bac_hai"] = (base + [(wq, orc(wq))], float(np.sqrt(max(wq @ G @ wq, 0))))
    log = [(E[0], s[0])] + [(0.5 * E[0] + 0.5 * E[k], orc(0.5 * E[0] + 0.5 * E[k])) for k in range(1, m)]
    b2 = sorted(range(1, m), key=lambda k: log[k][1])[:2]; v = (E[0] + E[b2[0]] + E[b2[1]]) / 3; log.append((v, orc(v))); out["Luoi"] = (log, None)
    log = [(E[0], s[0])]; x = E[0].copy(); fx = s[0]; step = 0.5
    while len(log) < 6:
        for k in range(1, m):
            if len(log) >= 6: break
            v = (1 - step) * x + step * E[k]; log.append((v, orc(v)))
            if log[-1][1] < fx: x, fx = v, log[-1][1]
        step /= 2
    out["Tung_huong"] = (log, None); return out, wq
rows, sens = [], []
for nd in (5, 4):
    for a, b in PAIRS:
        Ca, ya = cache[a]; Cb, yb = cache[b]; e0 = np.eye(5)[0]; m0a, m0b = score(Ca, ya, e0), score(Cb, yb, e0)
        res, wq = strategies(Ca, ya, nd)
        for k, (log, pred) in res.items():
            i = int(np.argmin([v for _, v in log])); w = log[i][0]
            if k in ("Bac_hai", "Nghich_diem"): w = log[-1][0] if log[-1][1] <= min(v for _, v in log) else w
            rows.append(dict(lam_tron=nd, ky_hoc=a, ky_ap=b, cach=k, luot=len(log), d_hoc=(score(Ca, ya, w) - m0a) * 1e5, d_ap=(score(Cb, yb, w) - m0b) * 1e5,
                             du_doan_dung=(None if pred is None else round((pred - score(Ca, ya, wq)) * 1e5, 2))))
        if nd == 5:
            for lam in (0.5, 1.0, 1.5):
                v = np.clip(e0 + lam * (wq - e0), 0, None); v /= v.sum()
                sens.append(dict(ky_hoc=a, ky_ap=b, he_so=lam, d_hoc=(score(Ca, ya, v) - m0a) * 1e5, d_ap=(score(Cb, yb, v) - m0b) * 1e5))
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "mo_phong_5_cach.csv"), index=False)
for nd in (5, 4):
    t = df[df.lam_tron == nd]; pv = t.pivot_table(index="cach", columns="ky_ap", values="d_ap")[["p17h1", "val1", "val2", "test"]]
    pv["TB_ap"] = pv.mean(1); pv["so_cap_tot"] = (pv[["p17h1", "val1", "val2", "test"]] < 0).sum(1); pv["TB_hoc"] = t.groupby("cach").d_hoc.mean(); pv["luot"] = t.groupby("cach").luot.first()
    print(f"\nLàm tròn {nd} chữ số — Δ (1e-5, âm = tốt) ở kỳ áp dụng (trọng số giữ nguyên từ kỳ trước):"); print(pv.round(1).sort_values("TB_ap").to_string())
    print("  sai số dự đoán của bậc hai ở kỳ học (1e-5):", t[t.cach == "Bac_hai"].du_doan_dung.tolist())
sd = pd.DataFrame(sens); sd.to_csv(os.path.join(OUT, "do_nhay_trong_so.csv"), index=False)
print("\nĐộ nhạy nghiệm bậc hai (dời từ mốc 0,5× / 1× / 1,5×), TB 4 cặp:"); print(sd.groupby("he_so")[["d_hoc", "d_ap"]].mean().round(1).to_string())

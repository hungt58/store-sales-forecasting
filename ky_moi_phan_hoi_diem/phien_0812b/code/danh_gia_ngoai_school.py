"""Đánh giá các hướng thay đổi CHỈ trên các dòng ngoài SCHOOL (phần chuyển được sang V7, vì SCHOOL trong V7 dùng mô hình chuyên riêng).
Hướng Δ = (cách mới − R_nhom). Báo cáo α tối ưu từng kỳ và Δ RMSLE khi áp α = 0,5 và 1. Học tiến theo thời gian như backtest_tron.py."""
import os, numpy as np, pandas as pd
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest_tron.py"), encoding="utf-8").read(); exec(src[:src.index("TEAM = [")])
TEAM = ["p16a", "val1", "val2", "test"]; rows = []
for t in TARGETS:
    tr = train_of(t); trt = [w for w in tr if w in TEAM]; y = D[t]["y"]; ns = D[t]["fam"] != SCH; med = np.median(D[t]["M"], 0)
    pT = predict(fit(trt), t); p1 = predict(fit(tr, recency(tr, 1)), t); pA = predict(fit(tr), t)
    for name, pN in [("N1_moi_hl1", p1), ("N2_trungvi0.2", 0.8 * pT + 0.2 * med), ("N12", 0.8 * p1 + 0.2 * med), ("R_tatca", pA), ("TB_deu_22", D[t]["M"].mean(0))]:
        d = (pN - pT)[ns]; e = (pT - y)[ns]; base = rm(pT[ns], y[ns])
        rows.append(dict(huong=name, ky=t, alpha_tot=-np.mean(d * e) / np.mean(d * d), d05=(rm(pT[ns] + 0.5 * d, y[ns]) - base) * 1e5, d1=(rm(pN[ns], y[ns]) - base) * 1e5))
df = pd.DataFrame(rows); df.round(3).to_csv(os.path.join(OUT, "danh_gia_ngoai_school.csv"), index=False)
for k in ["alpha_tot", "d1"]:
    p = df.pivot(index="huong", columns="ky", values=k)[TARGETS]
    if k == "d1": p["TB"] = p.mean(1); p["so_ky_tot"] = (p[TARGETS] < 0).sum(1)
    print(f"\n{k} (ngoài SCHOOL; d1 = Δ RMSLE 1e-5 khi áp trọn hướng):"); print(p.round(2).to_string())

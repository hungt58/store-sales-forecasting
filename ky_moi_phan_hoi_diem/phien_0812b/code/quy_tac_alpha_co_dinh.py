"""Quy tắc học tiến cho hướng hình dạng HFV2_Full4Y: α(t) = trung vị α trong-kỳ của mọi kỳ có nhãn TRƯỚC t (bỏ p17h2).
Áp lên t, so với nền R_nhom; độ nhạy 0,5α/1,5α. Sau đó dựng hướng trên kỳ chấm theo đúng phép biến đổi đã kiểm định
(d = α·[hình dạng(HFV2) − hình dạng(nền 0,36634)], ngoài SCHOOL) và ước tính điểm V7 + d từ kho cùng bộ chấm."""
import os, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, "backtest_tron.py"), encoding="utf-8").read(); exec(src[:src.index("TEAM = [")])
al = pd.read_csv(os.path.join(OUT, "alpha_theo_ky.csv")).set_index("ky").alpha_HFV2
TEAM = ["p16a", "val1", "val2", "test"]; n = "Neural_HFV2_Full4Y_MS3"; rows = []
for t in TARGETS:
    prev = [w for w in WINS[:WINS.index(t)] if w != "p17h2"]; a = float(np.median(al.loc[prev]))
    d = D[t]; ns = d["fam"] != SCH; sid = (pd.Series(d["store"]).astype(str).values + "|" + d["fam"])[ns]
    sm = lambda v: pd.Series(v).groupby(sid).transform("mean").to_numpy(); M = d["M"].astype(np.float64)[:, ns]; y = d["y"][ns]
    b = predict(fit([w for w in train_of(t) if w in TEAM]), t)[ns]; u = M[B.index(n)]; dd = (u - sm(u)) - (b - sm(b)); r0 = rm(b, y)
    rows.append(dict(ky=t, alpha_tu_ky_truoc=a, alpha_trong_ky=al.loc[t], d=(rm(b + a * dd, y) - r0) * 1e5, d_05=(rm(b + .5 * a * dd, y) - r0) * 1e5, d_15=(rm(b + 1.5 * a * dd, y) - r0) * 1e5))
df = pd.DataFrame(rows); df.loc["TB"] = df.mean(numeric_only=True); df.to_csv(os.path.join(OUT, "quy_tac_alpha_co_dinh.csv")); print(df.round(2).to_string())
# ---- kỳ chấm ----
ROOT = os.path.expanduser("~/mnt/store-sales-forecasting"); ss = pd.read_csv(f"{ROOT}/data/sample_submission.csv").id.values
L = lambda f: np.log1p(pd.read_csv(f).set_index("id").loc[ss].sales.values)
b634 = L(f"{ROOT}/ml_tang2_v6b/inputs/submission_v18d_H2_amp28_p16_non_school.csv")
K = D["kag"]; nsk = K["fam"] != SCH; sidk = pd.Series(K["store"]).astype(str).values + "|" + K["fam"]
smk = lambda v: pd.Series(v).groupby(sidk).transform("mean").to_numpy(); u = K["M"][B.index(n)].astype(np.float64)
a_k = float(np.median(al.drop("p17h2"))); np.save(os.path.expanduser("~/work/huong_hd_kag.npy"), np.where(nsk, (u - smk(u)) - (b634 - smk(b634)), 0.0))
print(f"\nα cho kỳ chấm (trung vị 7 kỳ, bỏ p17h2) = {a_k:.3f}")

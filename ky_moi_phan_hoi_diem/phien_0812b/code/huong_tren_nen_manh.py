"""Kiểm lại các hướng tốt nhất trên NỀN MẠNH NHẤT có dự báo ngoài mẫu: oof_*.csv của nhóm (bản trộn 0,36634, LOWO; val2 0,38007, test 0,37725).
Lưu ý: nền val2 được học có dùng kỳ test (LOWO) → chỉ ảnh hưởng bước học α; nền test không dùng nhãn test. Chỉ ngoài SCHOOL.
α học ở val2 (đáy parabol), giữ nguyên áp test; báo thêm 0,5α và 1,5α."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "huong_moi_ngoai_school.py"), encoding="utf-8").read().split("sm = lambda")[0])
V6 = os.path.join(ROOT, "ml_tang2_v6b")
O = {w: np.log1p(pd.read_csv(os.path.join(V6, f"oof_{w}.csv")).pred.to_numpy())[NS[w]] for w in ("val2", "test")}
sm = lambda v, w: pd.Series(v).groupby(SID[w]).transform("mean").to_numpy(); shape = lambda v, w: v - sm(v, w)
print(f"nền oof ngoài SCHOOL: val2 {rm(O['val2'], Y['val2']):.5f} test {rm(O['test'], Y['test']):.5f}")
cand = {}
for n in ["V21_HFV2_Full4Y", "Neural_HFV2_Full4Y", "Neural_HFV2_Full4Y_Huber", "V21_HFV2_Full4Y_Huber", "Neural_HurdleFactor", "Neural_Graph"]:
    i = names.index(n); cand[("hinh_dang", n)] = {w: shape(A[w][i], w) - shape(O[w], w) for w in O}
    cand[("tho", n)] = {w: A[w][i] - O[w] for w in O}
for n in ["V19_StoreDecomp", "V20_StoreDecomp_DistH", "V22_StoreDecomp_HolPromo", "V19_TxCrossFam", "V23_BayesDiscreteCount"]:
    if n in names: i = names.index(n); cand[("tho", n)] = {w: A[w][i] - O[w] for w in O}
cand[("tho", "TB_deu_59")] = {w: A[w].mean(0) - O[w] for w in O}
cand[("hinh_dang", "TB_deu_59")] = {w: shape(A[w].mean(0), w) - shape(O[w], w) for w in O}
rows = []
for (k, n), d in cand.items():
    a = -np.mean(d["val2"] * (O["val2"] - Y["val2"])) / np.mean(d["val2"] ** 2)
    if k == "tho": a = float(np.clip(a, 0, 1))
    b = rm(O["test"], Y["test"]); at = -np.mean(d["test"] * (O["test"] - Y["test"])) / np.mean(d["test"] ** 2)
    rows.append(dict(loai=k, ten=n, alpha_val2=a, alpha_test=at, d_test=(rm(O["test"] + a * d["test"], Y["test"]) - b) * 1e5,
                     d_05=(rm(O["test"] + .5 * a * d["test"], Y["test"]) - b) * 1e5, d_15=(rm(O["test"] + 1.5 * a * d["test"], Y["test"]) - b) * 1e5))
df = pd.DataFrame(rows).sort_values("d_test"); df.to_csv(os.path.join(OUT, "huong_tren_nen_manh.csv"), index=False); print(df.round(3).to_string(index=False))

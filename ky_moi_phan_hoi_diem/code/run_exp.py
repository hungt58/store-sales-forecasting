import pickle, numpy as np, pandas as pd
from exp_lib import *
raw, B = load(); fr = {w: prep(f) for w, (f, M) in raw.items()}
pickle.dump(fr, open("fr_prep.pkl", "wb"))
EXPS = {
 "X1 ngày lương (cuối tháng/1/15/16/2), s=1": (cat_fit("pay"), cat_apply("pay")),
 "X1b ngày lương, s=0,5": (cat_fit("pay"), cat_apply("pay", .5)),
 "X1c ngày lương × họ, s=0,5": (cat_fit(["family","pay"]), cat_apply(["family","pay"], .5)),
 "X2 thứ × họ, s=0,5": (cat_fit(["family","dow"]), cat_apply(["family","dow"], .5)),
 "X3 xu hướng theo h mỗi họ, s=0,5": (slope_fit, slope_apply(.5)),
 "X4 neo mức về TB 14 ngày": (anchor_fit("m14"), anchor_apply("m14")),
 "X4b neo mức về TB 7 ngày": (anchor_fit("m7"), anchor_apply("m7")),
 "X5 nhảy khuyến mãi, s=0,5": (cat_fit("pj"), cat_apply("pj", .5)),
 "X5b nhảy KM × họ, s=0,5": (cat_fit(["family","pj"]), cat_apply(["family","pj"], .5)),
 "X6 ép 0 chuỗi không bán 56 ngày": (zero_fit, zero_apply),
}
rows = []
for name, (fit, ap) in EXPS.items():
    res = evaluate(fr, fit, ap)
    d = {w: res[w][1] - res[w][0] for w in res}
    rows.append(dict(thu_nghiem=name, **{w: round(d[w] * 1e5, 1) for w in d}, tb=round(np.mean(list(d.values())) * 1e5, 1),
                     so_ky_tot=sum(v < 0 for v in d.values())))
    print(rows[-1], flush=True)
base = {w: round(score(fr[w], fr[w].p.values), 5) for w in TARGETS}
print("NỀN:", base)
pd.DataFrame(rows).to_csv("exp_round1.csv", index=False)

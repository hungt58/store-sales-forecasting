"""V5 = V3c (0,36585) + λ·(mức 16 ngày từ mô hình mức v2 − mức hiện tại của chuỗi), không áp SCHOOL, cắt ±0,3.
V5a: λ 0,2 (giữ cả phần dịch mức chung) | V5b: λ 0,2, căn giữa (chỉ mức tương đối giữa các chuỗi) | V5c: λ 0,15 thô.
Mô hình mức cho kag: TB 3 seed.   Chạy: python pp/hier/export_v5.py"""
import os, sys, numpy as np, pandas as pd; sys.path.insert(0, "pp/hier")
import importlib.util as iu
spec = iu.spec_from_file_location("lvl2", "pp/hier/lvl2.py"); L2 = iu.module_from_spec(spec); spec.loader.exec_module(L2)
fn = "pp/hier/out/lvl_v2_kag_3seed.pkl"
if not os.path.exists(fn):
    Es = [pd.read_pickle("pp/hier/out/lvl_v2_kag.pkl")] + [L2.run(L2.H.CUTS["kag"], seed=s)[0] for s in (1, 2)]
    E = Es[0].copy(); E["lvl_hat"] = np.mean([e.lvl_hat.values for e in Es], axis=0); E.to_pickle(fn)
    print("tương quan giữa seed:", np.corrcoef([e.lvl_hat.values for e in Es]).round(4).tolist())
E = pd.read_pickle(fn)
SRC = "/mnt/user-data/outputs/ml_subs/submission_v18d_ml_V3c_top5_a060.csv"; OUT = "/mnt/user-data/outputs/ml_subs"
te = pd.read_csv("data/test.csv", parse_dates=["date"]); v = pd.read_csv(SRC, float_precision="round_trip")
d = te[["id", "store_nbr", "family"]].merge(v, on="id"); assert len(d) == 28512
lv = np.log1p(d.sales.values); pbar = pd.Series(lv).groupby([d.store_nbr.values, d.family.values]).transform("mean").values
lh = d[["store_nbr", "family"]].merge(E, on=["store_nbr", "family"], how="left").lvl_hat.values
ns = (d.family != "SCHOOL AND OFFICE SUPPLIES").values
x = np.where(ns, np.clip(np.nan_to_num(lh - pbar), -0.3, 0.3), 0.0)
print("kag: TB x", round(x[ns].mean(), 4), "sd", round(x[ns].std(), 4), "tỷ lệ bị cắt", round((np.abs(np.nan_to_num(lh - pbar)[ns]) > 0.3).mean(), 4))
xc = np.where(ns, x - x[ns].mean(), 0.0)
rep = []
for name, add in (("V5a_lvl_l020", 0.2 * x), ("V5b_lvl_l020_cen", 0.2 * xc), ("V5c_lvl_l015", 0.15 * x)):
    q = np.expm1(np.maximum(lv + add, 0)); q = np.where(add != 0, q, d.sales.values)
    assert np.isfinite(q).all() and (q >= 0).all()
    out = f"{OUT}/submission_v18d_ml_{name}.csv"; pd.DataFrame({"id": d.id, "sales": q}).to_csv(out, index=False)
    dl = np.log1p(q) - lv
    rep.append(dict(file=os.path.basename(out), rows_changed=int((q != d.sales.values).sum()), rms_dlog=float(np.sqrt((dl ** 2).mean())), mean_dlog=float(dl.mean()),
                    sum_pct=float(100 * (q.sum() / d.sales.sum() - 1))))
print(pd.DataFrame(rep).round(5).to_string())

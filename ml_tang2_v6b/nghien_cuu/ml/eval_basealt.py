"""So sánh đánh giá trên nền sạch (pb) và nền kiểu Kaggle (p = pb_alt): V3 OOF (hình dạng, α0,6) và V5 (mức tương đối, λ0,2, bỏ SCHOOL, căn giữa)."""
import pickle, numpy as np, pandas as pd
fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
rows = []
for w in ["p16c", "p16a", "p16b", "p17h2", "p17h1", "val1", "val2", "test", "p15b"]:
    f = fr[w][0].reset_index(drop=True); m = f.clean.values; y = f.ly.values; key = [f.store_nbr.values, f.family.values]
    adj = np.load(f"pp/ml/out/cvadj_old7_9w_{w}.npy"); ns = (f.family != "SCHOOL AND OFFICE SUPPLIES").values
    E = pd.read_pickle(f"pp/hier/out/lvl_v2_{w}.pkl"); lh = f[["store_nbr", "family"]].merge(E, on=["store_nbr", "family"], how="left").lvl_hat.values
    r = dict(win=w, kag_like=w in ("p16b", "p16c", "p17h1", "p17h2", "p15b"))
    for nm_, base in (("sach", np.maximum(f.pb.values, 0)), ("kag", np.maximum(f.p.values, 0))):
        b0 = rm((y - base)[m]); q = np.maximum(base + 0.6 * adj, 0); r[f"V3_{nm_}"] = rm((y - q)[m]) - b0
        pbar = pd.Series(base).groupby(key).transform("mean").values; x = np.where(ns, np.clip(np.nan_to_num(lh - pbar), -0.3, 0.3), 0)
        xc = np.where(ns, x - x[ns & m].mean(), 0); q2 = np.maximum(q + 0.2 * xc, 0); r[f"V5b_{nm_}"] = rm((y - q2)[m]) - rm((y - q)[m])
        r[f"sd_x_{nm_}"] = x[ns & m].std()
    rows.append(r)
R = pd.DataFrame(rows); pd.set_option("display.width", 200); print(R.round(6).to_string())
print(R.groupby("kag_like")[[c for c in R.columns if c.startswith(("V3", "V5"))]].mean().round(6).to_string())

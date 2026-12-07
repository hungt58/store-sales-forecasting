"""Phân rã sai số pb theo cấp phân cấp: MSE = thành phần (kỳ×cửa hàng) + (ngày×cửa hàng) + (kỳ×họ) + (ngày×họ) + (chuỗi) + phần còn lại."""
import pickle, numpy as np, pandas as pd
z = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
for w in ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2", "test", "p15b"]:
    f = z[w][0]; f = f[f.clean].copy(); f["r"] = f.ly - np.maximum(f.pb, 0); tot = (f.r ** 2).mean()
    out = {"win": w, "rmsle": np.sqrt(tot)}; res = f.r.copy()
    for name, key in (("mean", None), ("store", ["store_nbr"]), ("fam", ["family"]), ("store_day", ["store_nbr", "date"]), ("fam_day", ["family", "date"]), ("series", ["store_nbr", "family"])):
        comp = pd.Series(res.mean(), index=f.index) if key is None else res.groupby([f[k] for k in key]).transform("mean")
        out[name] = (comp ** 2).mean() / tot; res = res - comp
    out["resid"] = (res ** 2).mean() / tot; print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()})

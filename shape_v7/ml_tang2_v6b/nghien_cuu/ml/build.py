"""Tầng 0: dự báo gốc "sạch" cho học máy tầng 2.
pb(w) = công thức bản 0,36634 nhưng trọng số blend KHÔNG BAO GIỜ thấy kỳ test (holdout cuối) hay chính kỳ w:
  ngoài SCHOOL: fit trên {p16a, val1, val2} \ {w};  SCHOOL: {val1, val2} \ {w};  rồi d28 a = 0,10.
Kag dùng đúng bản mốc (p). Lưu pp/ml/frames_ml.pkl.  Chạy: python pp/ml/build.py"""
import sys, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, "pp"); sys.path.insert(0, ".")
exec(open("pp/pp_data.py").read().split("frames = {}")[0])     # nạp DATA cho blendlab
from pp_lib import load, EXCL
fr, B_ = load()
SCH = "SCHOOL AND OFFICE SUPPLIES"
out = {}
for w, (f, M) in fr.items():
    f = f.copy()
    if w == "kag":
        f["pb"] = f.p
    else:
        ns_ws = tuple(x for x in ("p16a", "val1", "val2") if x != w); sc_ws = tuple(x for x in ("val1", "val2") if x != w)
        pA = bl.predict(bl.fit(ns_ws), w); pS = bl.predict(bl.fit(sc_ws), w)
        s = (f.family == SCH).values; p0 = np.where(s, pS, pA)
        pm = pd.Series(p0, index=f.index).groupby([f.store_nbr, f.family]).transform("mean"); g = f.m28 - pm
        gd = (g - g.groupby(f.family).transform("mean")).fillna(0).values
        f["pb0"] = p0; f["pb"] = np.where(s, p0, p0 - 0.10 * gd)
    f["clean"] = ~f.store_nbr.isin(EXCL.get(w, []))
    if w != "kag":
        t = f.groupby(["date", "store_nbr"]).sales.transform("sum"); f["clean"] &= ~f.store_nbr.isin(set(f.loc[t == 0, "store_nbr"]))
        print(f"{w:6s} pb {np.sqrt(np.mean((f.ly-np.maximum(f.pb,0))[f.clean]**2)):.5f} | p(mốc) {np.sqrt(np.mean((f.ly-np.maximum(f.p,0))[f.clean]**2)):.5f} | sạch {f.clean.mean():.3f}", flush=True)
    out[w] = (f, M)
pickle.dump({"frames": out, "B": B_}, open("pp/ml/frames_ml.pkl", "wb")); print("ok")

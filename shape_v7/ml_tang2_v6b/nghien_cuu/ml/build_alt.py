"""Dự báo nền 'giống Kaggle' cho kỳ có nhãn: trọng số blend fit đúng như bản kag —
ngoài SCHOOL: {p16a, val1, val2, test} \\ {w};  SCHOOL: {val1, val2, test} \\ {w};  rồi d28 a = 0,10.
Với p16b, p16c, p17h1, p17h2, p15b: GIỐNG HỆT quy trình kag (4 kỳ / 3 kỳ). Lưu pp/ml/pb_alt.pkl {w: pb_alt (theo thứ tự frames_ml)}."""
import sys, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, "pp"); sys.path.insert(0, ".")
exec(open("pp/pp_data.py").read().split("frames = {}")[0])
SCH = "SCHOOL AND OFFICE SUPPLIES"
z = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]; out = {}
for w, (f, M) in z.items():
    if w == "kag": continue
    ns_ws = tuple(x for x in ("p16a", "val1", "val2", "test") if x != w); sc_ws = tuple(x for x in ("val1", "val2", "test") if x != w)
    pA = bl.predict(bl.fit(ns_ws), w); pS = bl.predict(bl.fit(sc_ws), w)
    s = (f.family == SCH).values; p0 = np.where(s, pS, pA)
    pm = pd.Series(p0, index=f.index).groupby([f.store_nbr, f.family]).transform("mean"); g = f.m28 - pm
    gd = (g - g.groupby(f.family).transform("mean")).fillna(0).values
    pa = np.where(s, p0, p0 - 0.10 * gd); out[w] = pa
    m = f.clean.values; y = f.ly.values
    print(f"{w:6s} pb(sạch) {np.sqrt(np.mean((y-np.maximum(f.pb,0))[m]**2)):.5f} | pb_alt(kiểu kag) {np.sqrt(np.mean((y-np.maximum(pa,0))[m]**2)):.5f} | RMS khác {np.sqrt(np.mean((pa-f.pb)**2)):.4f}", flush=True)
pickle.dump(out, open("pp/ml/pb_alt.pkl", "wb")); print("ok")

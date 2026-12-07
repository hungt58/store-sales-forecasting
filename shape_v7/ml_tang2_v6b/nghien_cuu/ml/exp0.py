import sys, time, numpy as np; sys.path.insert(0, "pp/ml"); from core import *
prm = dict(lr=0.03, leaves=15, mdl=400, ff=0.7, l2=10)
res = []
for w in INNER:
    t = time.time(); tr = [x for x in INNER if x != w]; X, y, _ = stack(tr)
    mc = fit_lgb(X, y, prm, 300)
    out = {a: None for a in (0.25, 0.5, 1.0)}
    for a in out:
        b, n, _ = eval_window(mc, w, a); out[a] = n - b
    print(w, f"gốc {b:.5f}", {a: round(v, 5) for a, v in out.items()}, f"{time.time()-t:.0f}s", flush=True)

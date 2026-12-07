import pickle, numpy as np, pandas as pd
fr = pickle.load(open("/home/claude/work/cal/pp/ml/frames_ml.pkl", "rb"))["frames"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
R = []
for w in ("val2", "test"):
    k = pd.read_csv(f"dump/keys_{w}.csv", parse_dates=["date"]); B = np.maximum(np.load(f"dump/v23b_routed_nohub_{w}.npy"), 0); y = np.log1p(np.load(f"dump/y_{w}.npy"))
    f = fr[w][0].reset_index(drop=True); f["adj"] = np.load(f"/home/claude/work/cal/pp/ml/out/cvadj_old7_9w_{w}.npy"); f["p_old"] = np.maximum(f.p.values, 0)
    k = k.merge(f[["date", "store_nbr", "family", "adj", "p_old"]], on=["date", "store_nbr", "family"], how="left")
    sch = (k.family == "SCHOOL AND OFFICE SUPPLIES").values; b0 = rm(y - B)
    for wo in (0.0, 0.1, 0.2, 0.3):
        base = (1 - wo) * B + wo * k.p_old.values
        for a in (0.0, 0.6):
            for nos in (False, True):
                if a == 0 and nos: continue
                adj = np.where(sch & nos, 0, k.adj.values)
                R.append(dict(win=w, w_old=wo, alpha=a, noSCH=nos, d=rm(y - np.maximum(base + a * adj, 0)) - b0))
D = pd.DataFrame(R); print(D.pivot_table(index=["w_old", "alpha", "noSCH"], columns="win", values="d").round(6).assign(mean=lambda x: x.mean(1)).to_string())

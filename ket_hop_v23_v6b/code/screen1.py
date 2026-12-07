"""Sàng lọc: áp điều chỉnh hình dạng (V3 OOF, căn giữa theo chuỗi) lên nền v23b ở val2/test."""
import pickle, numpy as np, pandas as pd
fr = pickle.load(open("/home/claude/work/cal/pp/ml/frames_ml.pkl", "rb"))["frames"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
for w in ("val2", "test"):
    k = pd.read_csv(f"dump/keys_{w}.csv", parse_dates=["date"]); B = np.load(f"dump/v23b_routed_nohub_{w}.npy"); y = np.log1p(np.load(f"dump/y_{w}.npy"))
    f = fr[w][0].reset_index(drop=True); adj = np.load(f"/home/claude/work/cal/pp/ml/out/cvadj_old7_9w_{w}.npy")
    f["adj"] = adj; f["p_old"] = np.maximum(f.p.values, 0)
    k = k.merge(f[["date", "store_nbr", "family", "adj", "p_old", "ly"]], on=["date", "store_nbr", "family"], how="left")
    assert k.adj.notna().all() and np.allclose(k.ly, y, atol=1e-5)
    Bc = np.maximum(B, 0); b0 = rm(y - Bc); o0 = rm(y - k.p_old)
    key = [k.store_nbr.values, k.family.values]; cen = lambda v: v - pd.Series(v).groupby(key).transform("mean").values
    print(f"{w}: v23b {b0:.5f} | nền cũ p {o0:.5f} | corr(adj, sai số hình dạng v23b) {np.corrcoef(k.adj, cen(y - Bc))[0,1]:+.3f} | corr(adj, sai số hình dạng cũ) {np.corrcoef(k.adj, cen(y - k.p_old))[0,1]:+.3f}")
    print("   Δ trên v23b theo α:", {a: round(rm(y - np.maximum(Bc + a * k.adj, 0)) - b0, 6) for a in (0.2, 0.4, 0.6, 0.8)})
    print("   Δ trên nền cũ theo α:", {a: round(rm(y - np.maximum(k.p_old + a * k.adj, 0)) - o0, 6) for a in (0.2, 0.4, 0.6, 0.8)})
    print("   RMS khác hình dạng v23b vs nền cũ:", round(rm(cen(Bc) - cen(k.p_old.values)), 4), "| corr(hình dạng v23b − cũ, adj):", round(np.corrcoef(cen(Bc) - cen(k.p_old.values), k.adj)[0, 1], 3))

"""Xuất bản kết hợp: nền v23b (Thịnh, 0,36615) + điều chỉnh hình dạng của tầng học sai số (căn giữa theo chuỗi), không áp SCHOOL.
Dùng: python export_combo.py <tên> <file_adj_kag.npy (thứ tự frames_ml kag)> <alpha> [noSCH=1] [w_old=0]"""
import sys, pickle, numpy as np, pandas as pd
name, adjf, alpha = sys.argv[1], sys.argv[2], float(sys.argv[3]); nos = (sys.argv[4] if len(sys.argv) > 4 else "1") == "1"; w_old = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
V23 = "/home/claude/work/v23/submissions/submission_v23b_routed_nohub.csv"; OLD = "/mnt/user-data/outputs/submission_v18d_H2_amp28_p16_non_school.csv"
te = pd.read_csv("/home/claude/work/cal/data/test.csv", parse_dates=["date"])
z = pickle.load(open("/home/claude/work/cal/pp/ml/frames_ml.pkl", "rb"))["frames"]["kag"][0].reset_index(drop=True)
z["adj"] = np.load(adjf); a = te[["id", "date", "store_nbr", "family"]].merge(z[["date", "store_nbr", "family", "adj"]], on=["date", "store_nbr", "family"], how="left")
assert a.adj.notna().all() and len(a) == 28512
v = pd.read_csv(V23, float_precision="round_trip").set_index("id").loc[te.id].sales.values
o = pd.read_csv(OLD, float_precision="round_trip").set_index("id").loc[te.id].sales.values
base = (1 - w_old) * np.log1p(v) + w_old * np.log1p(o)
adj = a.adj.values
if nos: adj = np.where(te.family.values == "SCHOOL AND OFFICE SUPPLIES", 0.0, adj)
q = np.expm1(np.maximum(base + alpha * adj, 0))
assert np.isfinite(q).all() and (q >= 0).all()
out = f"/mnt/user-data/outputs/combo_subs/submission_combo_{name}.csv"; import os; os.makedirs(os.path.dirname(out), exist_ok=True)
pd.DataFrame({"id": te.id, "sales": q}).to_csv(out, index=False)
d = np.log1p(q) - np.log1p(v)
print(name, "khác v23b: RMS", round(float(np.sqrt((d ** 2).mean())), 5), "TB", round(float(d.mean()), 5), "| tổng sales", round(100 * (q.sum() / v.sum() - 1), 3), "%")

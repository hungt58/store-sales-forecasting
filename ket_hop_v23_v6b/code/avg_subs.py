"""Trung bình (trọng số) trong không gian log1p của các submission: python avg_subs.py <tên> <file1>:<w1> <file2>:<w2> ..."""
import sys, numpy as np, pandas as pd
name = sys.argv[1]; parts = [a.rsplit(":", 1) for a in sys.argv[2:]]
ws = np.array([float(w) for _, w in parts]); ws = ws / ws.sum()
ss = pd.read_csv("/home/claude/work/cal/data/sample_submission.csv")
L = np.vstack([np.log1p(pd.read_csv(f).set_index("id").loc[ss.id].sales.values) for f, _ in parts])
q = np.expm1(np.maximum(ws @ L, 0)); assert np.isfinite(q).all() and len(q) == 28512
out = f"/mnt/user-data/outputs/combo_subs/submission_combo_{name}.csv"; pd.DataFrame({"id": ss.id, "sales": q}).to_csv(out, index=False); print(out)

"""Kiểm tra định dạng submission: tiêu đề id,sales; đủ 28.512 dòng; id trùng khớp và đúng thứ tự sample_submission;
id không lặp; sales là số hữu hạn, không âm, không thiếu.  Dùng: python code/kiem_tra_submission.py file1.csv [file2.csv ...]"""
import sys, numpy as np, pandas as pd, os
ROOT = os.path.expanduser("~/mnt/store-sales-forecasting")
def check(f):
    ss = pd.read_csv(os.path.join(ROOT, "data/sample_submission.csv"))
    head = open(f).readline().strip(); s = pd.read_csv(f)
    loi = []
    if head != "id,sales": loi.append(f"tiêu đề '{head}'")
    if len(s) != 28512: loi.append(f"{len(s)} dòng")
    if not s.id.is_unique: loi.append("id lặp")
    if len(s) == len(ss) and not (s.id.values == ss.id.values).all(): loi.append("id sai thứ tự/khác mẫu")
    v = pd.to_numeric(s.sales, errors="coerce")
    if v.isna().any(): loi.append(f"{int(v.isna().sum())} giá trị thiếu/không phải số")
    if not np.isfinite(v.fillna(0)).all(): loi.append("có inf")
    if (v < 0).any(): loi.append(f"{int((v < 0).sum())} giá trị âm")
    return loi
if __name__ == "__main__":
    bad = 0
    for f in sys.argv[1:]:
        l = check(f); bad += bool(l); print(("OK   " if not l else "LỖI  ") + os.path.basename(f) + ("" if not l else ": " + "; ".join(l)))
    sys.exit(1 if bad else 0)

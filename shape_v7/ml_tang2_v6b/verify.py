"""So file V6b vừa tạo với bản đã nộp (0,36584)."""
import numpy as np, pandas as pd, sys
a = pd.read_csv("inputs/ref_V6b_0.36584.csv"); b = pd.read_csv("outputs/submission_v18d_ml_V6b_V6plusV3c_a060.csv")
assert len(b) == 28512 and (a.id.values == b.id.values).all() and np.isfinite(b.sales).all() and (b.sales >= 0).all()
d = np.log1p(b.sales.values) - np.log1p(a.sales.values)
print(f"Số dòng 28512, id khớp. Chênh log1p so với bản đã nộp: lớn nhất {np.abs(d).max():.2e}, RMS {np.sqrt((d**2).mean()):.2e}")
print("KẾT QUẢ:", "TRÙNG KHỚP" if np.abs(d).max() < 1e-6 else ("GẦN KHỚP (sai khác số học nhỏ)" if np.sqrt((d**2).mean()) < 1e-3 else "KHÁC — kiểm tra lại phiên bản thư viện"))

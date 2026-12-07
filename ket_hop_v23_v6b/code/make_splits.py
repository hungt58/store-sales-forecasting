"""Tạo data/validate_split.csv và data/test_split.csv theo đúng thứ tự dòng gốc của train.csv (thứ tự cache v19–v23 dùng)."""
import pandas as pd
r = pd.read_csv("data/train.csv")
for nm, a, b in (("validate_split.csv", "2017-07-15", "2017-07-30"), ("test_split.csv", "2017-07-31", "2017-08-15")):
    r[(r.date >= a) & (r.date <= b)].to_csv(f"data/{nm}", index=False)

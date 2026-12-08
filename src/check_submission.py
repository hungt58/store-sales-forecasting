"""Read-only submission checks. Hard errors exit 1; warnings alone exit 0.

Zero-series membership comes from raw historical sales since 2015-06-01,
not from the forecasts. The last 16 raw history days are used for family
comparisons, and their last 7 calendar days for seasonal naive. No model,
checkpoint, training or inference is needed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
EXPECTED_ROWS = 28512
EXPECTED_ZERO_SERIES = 57
HISTORY_START = pd.Timestamp("2015-06-01")
RECENT_START = pd.Timestamp("2017-07-31")
CUTOFF = pd.Timestamp("2017-08-15")


@dataclass
class CheckResult:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    joined: pd.DataFrame | None = None
    family_comparison: pd.DataFrame | None = None
    correlation: float | None = None
    statistics: dict = field(default_factory=dict)
    top10: pd.DataFrame | None = None

    @property
    def exit_code(self):
        return int(bool(self.errors))


def read_raw_history(path):
    """One scan for historically all-zero pairs and the full recent 16 days."""
    aggregates, recent = [], []
    for chunk in pd.read_csv(path, usecols=["date", "store_nbr", "family", "sales"],
                             parse_dates=["date"], chunksize=200000):
        chunk["date"] = pd.to_datetime(chunk.date, errors="raise")
        if chunk.date.isna().any():
            raise ValueError("Lịch sử gốc có ngày bị thiếu")
        selected = chunk.loc[chunk.date.between(HISTORY_START, CUTOFF)].copy()
        if selected.empty:
            continue
        selected["sales"] = pd.to_numeric(selected.sales, errors="raise")
        if selected[["store_nbr", "family", "sales"]].isna().any().any():
            raise ValueError("Lịch sử gốc thiếu store_nbr/family/sales")
        values = selected.sales.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Lịch sử gốc có sales âm hoặc không hữu hạn")
        aggregates.append(selected.groupby(["store_nbr", "family"]).sales.max())
        window = selected.loc[selected.date >= RECENT_START]
        if len(window):
            recent.append(window.copy())
    if not aggregates:
        raise ValueError("Không có lịch sử từ 2015-06-01 đến 2017-08-15")
    maxima = pd.concat(aggregates).groupby(level=[0, 1]).max()
    zero_keys = set(maxima.loc[maxima.eq(0)].index.tolist())
    last16 = pd.concat(recent, ignore_index=True) if recent else pd.DataFrame()
    return zero_keys, last16


def _integer_ids(values):
    numeric = pd.to_numeric(values, errors="coerce")
    array = numeric.to_numpy(dtype=float)
    if not (np.isfinite(array).all() and np.equal(array, np.floor(array)).all()):
        return None
    # Python ints avoid overflow on malformed out-of-range IDs. Exact matching
    # against template IDs is still required before joining any metadata.
    return pd.Series([int(v) for v in numeric], index=values.index)


def validate_hard_checks(submission, template, test, zero_keys):
    result = CheckResult()
    if len(submission) != EXPECTED_ROWS:
        result.errors.append(f"Số dòng phải là 28.512; thực tế {len(submission):,}")
    if list(submission.columns) != ["id", "sales"]:
        result.errors.append(f"Cần đúng hai cột theo thứ tự id,sales; thực tế {list(submission.columns)}")
    if not {"id", "sales"} <= set(submission.columns):
        return result
    ids = _integer_ids(submission.id)
    if ids is None:
        result.errors.append("ID có NaN, inf, giá trị không phải số nguyên hoặc không phải số")
    numeric_sales = pd.to_numeric(submission.sales, errors="coerce")
    sales = numeric_sales.to_numpy(dtype=float)
    if np.isnan(sales).any():
        result.errors.append(f"sales có {int(np.isnan(sales).sum())} NaN/giá trị không phải số")
    if np.isinf(sales).any():
        result.errors.append(f"sales có {int(np.isinf(sales).sum())} giá trị inf")
    if (sales < 0).any():
        result.errors.append(f"sales có {int((sales < 0).sum())} giá trị âm")

    if "id" not in template:
        result.errors.append("sample_submission.csv thiếu cột id")
        return result
    template_ids = _integer_ids(template.id)
    if (template_ids is None or len(template) != EXPECTED_ROWS
            or template_ids.duplicated().any()):
        result.errors.append("sample_submission.csv không có đúng 28.512 ID nguyên duy nhất")
        return result
    if not {"id", "date", "store_nbr", "family"} <= set(test.columns):
        result.errors.append("test.csv thiếu id/date/store_nbr/family để kiểm tra chuỗi")
        return result
    test_ids = _integer_ids(test.id)
    if (test_ids is None or test_ids.duplicated().any() or len(test) != EXPECTED_ROWS
            or set(test_ids) != set(template_ids)
            or test[["store_nbr", "family", "date"]].isna().any().any()
            or test.duplicated(["store_nbr", "family", "date"]).any()):
        result.errors.append("test.csv có ID/metadata trùng, thiếu hoặc không khớp mẫu nộp")
        return result
    if not test.groupby(["store_nbr", "family"]).size().eq(16).all():
        result.errors.append("test.csv không có đủ 16 dòng cho mỗi chuỗi")
        return result
    if ids is None:
        return result
    if ids.duplicated().any():
        examples = ids.loc[ids.duplicated()].unique()[:5].tolist()
        result.errors.append(f"Có {int(ids.duplicated().sum())} ID trùng; ví dụ {examples}")
    missing, extra = set(template_ids)-set(ids), set(ids)-set(template_ids)
    if missing:
        result.errors.append(f"Thiếu {len(missing)} ID so với mẫu; ví dụ {sorted(missing)[:5]}")
    if extra:
        result.errors.append(f"Thừa/sai {len(extra)} ID so với mẫu; ví dụ {sorted(extra)[:5]}")
    if ids.tolist() != template_ids.tolist():
        result.errors.append("Thứ tự ID không trùng hoàn toàn với sample_submission.csv")
    if missing or extra or ids.duplicated().any() or len(submission) != EXPECTED_ROWS:
        return result

    normalized = pd.DataFrame({"id": ids.to_numpy(), "sales": numeric_sales.to_numpy()})
    metadata = test[["id", "date", "store_nbr", "family"]].copy()
    metadata["id"] = test_ids.to_numpy()
    result.joined = normalized.merge(metadata, on="id", how="left", sort=False, validate="one_to_one")
    keys = set(zip(metadata.store_nbr, metadata.family))
    if len(zero_keys) != EXPECTED_ZERO_SERIES:
        result.errors.append(f"Lịch sử phải xác định đúng 57 chuỗi toàn zero; tìm được {len(zero_keys)}")
    if not zero_keys <= keys:
        result.errors.append(f"Có {len(zero_keys-keys)} chuỗi zero không xuất hiện trong test.csv")
    cold = result.joined.loc[[key in zero_keys for key in zip(result.joined.store_nbr, result.joined.family)]]
    if len(cold) != EXPECTED_ZERO_SERIES*16:
        result.errors.append(f"Nhóm 57 chuỗi phải có 912 dòng; thực tế {len(cold)}")
    bad = cold.loc[cold.sales.ne(0)]
    if len(bad):
        bad_keys = bad[["store_nbr", "family"]].drop_duplicates()
        result.errors.append(f"Luật zero bị vi phạm: {len(bad)} dòng thuộc {len(bad_keys)} chuỗi; "
                             f"ví dụ {list(bad_keys.itertuples(index=False, name=None))[:5]}")
    return result


def add_soft_checks(result, recent):
    joined = result.joined
    if joined is None:
        result.warnings.append("Không thể thống kê/so sánh theo chuỗi vì ID hoặc metadata không hợp lệ")
        return
    sales = joined.sales.to_numpy(dtype=float)
    if not np.isfinite(sales).all() or (sales < 0).any():
        result.warnings.append("Bỏ qua thống kê và log1p do sales không hợp lệ; xem lỗi cứng")
        return
    result.statistics = {"max": float(sales.max()), "mean": float(sales.mean()),
                         "zero_ratio": float((sales == 0).mean()), "rows": len(joined)}
    result.top10 = joined.nlargest(10, "sales")[["id", "date", "store_nbr", "family", "sales"]]
    if recent.empty:
        result.warnings.append("Không có lịch sử 31/07–15/08/2017 để so sánh nhóm hàng/seasonal naive")
        return
    if recent.duplicated(["store_nbr", "family", "date"]).any():
        result.warnings.append("Lịch sử cuối có khóa chuỗi/ngày trùng; bỏ so sánh nhóm hàng/seasonal naive")
        return
    if (recent.date.nunique() != 16 or recent.date.min() != RECENT_START or recent.date.max() != CUTOFF
            or not recent.groupby(["store_nbr", "family"]).size().eq(16).all()):
        result.warnings.append("Lịch sử 16 ngày không đầy đủ; so sánh nhóm hàng có thể thiếu dữ liệu")
    predicted_daily = joined.groupby(["family", "date"]).sales.sum().groupby(level=0).mean()
    actual_daily = recent.groupby(["family", "date"]).sales.sum().groupby(level=0).mean()
    comparison = pd.concat([predicted_daily.rename("predicted_daily_mean"),
                            actual_daily.rename("actual_daily_mean")], axis=1)
    comparison["change_percent"] = np.nan
    for family, row in comparison.iterrows():
        predicted, actual = row.predicted_daily_mean, row.actual_daily_mean
        if pd.isna(predicted) or pd.isna(actual):
            result.warnings.append(f"Nhóm {family}: thiếu dữ liệu dự báo hoặc lịch sử để so trung bình")
            continue
        percent = (predicted/actual-1)*100 if actual else (0. if predicted == 0 else np.inf)
        comparison.loc[family, "change_percent"] = percent
        if abs(percent) > 50:
            change = "không giới hạn (mốc lịch sử bằng 0)" if np.isinf(percent) else f"{percent:+.2f}%"
            result.warnings.append(f"Nhóm {family}: trung bình tổng bán/ngày dự báo={predicted:.6g}, "
                                   f"lịch sử={actual:.6g}, lệch={change} (>50%)")
    result.family_comparison = comparison

    # Future days 1..16 repeat the seven raw sales values of Aug 9..15.
    # Raw history is complete here; if a lag is missing, warn rather than
    # silently inventing values or treating the warning as a hard failure.
    offsets = (joined.date-CUTOFF).dt.days.to_numpy()-1
    if not ((offsets >= 0) & (offsets < 16)).all():
        result.warnings.append("Ngày trong test.csv không thuộc 16/08–31/08/2017; không so seasonal naive")
        return
    lag_rows = joined[["id", "store_nbr", "family"]].copy()
    lag_rows["date"] = CUTOFF-pd.Timedelta(days=6)+pd.to_timedelta(offsets % 7, unit="D")
    naive = lag_rows.merge(recent[["store_nbr", "family", "date", "sales"]],
                           on=["store_nbr", "family", "date"], how="left", sort=False,
                           validate="many_to_one")
    if naive.sales.isna().any():
        result.warnings.append("Thiếu ngày trong tuần cuối lịch sử; không tính được tương quan seasonal naive")
        return
    a, b = np.log1p(sales), np.log1p(naive.sales.to_numpy(dtype=float))
    if a.std() == 0 or b.std() == 0:
        result.warnings.append("Tương quan log1p không xác định: dự báo hoặc seasonal naive là vector hằng")
        return
    correlation = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(correlation):
        result.warnings.append("Tương quan log1p không hữu hạn")
    else:
        result.correlation = correlation
        if correlation < .8:
            result.warnings.append(f"Tương quan log1p với seasonal naive={correlation:.6f}, thấp hơn 0,8")


def print_result(result):
    if result.statistics:
        s = result.statistics
        print(f"Thống kê: max={s['max']:.6f}; trung bình={s['mean']:.6f}; "
              f"tỉ lệ sales=0: {s['zero_ratio']:.4%}")
        print("10 dòng sales lớn nhất:")
        print(result.top10.to_string(index=False))
    if result.correlation is not None:
        print(f"Tương quan Pearson log1p(submission), log1p(seasonal naive): {result.correlation:.6f}")
    for warning in result.warnings:
        print(f"CẢNH BÁO: {warning}")
    if result.errors:
        print(f"LỖI CỨNG ({len(result.errors)}):")
        for error in result.errors:
            print(f"- {error}")
    else:
        print("SUBMISSION OK")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", nargs="?", type=Path, default=ROOT/"submission.csv")
    parser.add_argument("--sample", type=Path, default=RAW/"sample_submission.csv")
    parser.add_argument("--test", type=Path, default=RAW/"test.csv")
    parser.add_argument("--history", type=Path, default=RAW/"train.csv")
    args = parser.parse_args(argv)
    try:
        submission = pd.read_csv(args.submission)
        template = pd.read_csv(args.sample)
        test = pd.read_csv(args.test, parse_dates=["date"])
        test["date"] = pd.to_datetime(test.date, errors="raise")
        zero_keys, recent = read_raw_history(args.history)
        result = validate_hard_checks(submission, template, test, zero_keys)
        add_soft_checks(result, recent)
    except (OSError, ValueError, KeyError, UnicodeError, pd.errors.ParserError) as error:
        result = CheckResult(errors=[f"Không thể đọc/kiểm tra dữ liệu: {error}"])
    print_result(result)
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())

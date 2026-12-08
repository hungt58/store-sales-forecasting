"""Load the user-provided, already filtered chronological data splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SPLIT_FILES = ("train_split.csv", "validate_split.csv", "test_split.csv")
REQUIRED_COLUMNS = {
    "id", "date", "store_nbr", "family", "sales", "onpromotion",
    "is_jan1", "is_jan2",
}


def load_splits(data_dir: str | Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, validate, test), preserving supplied rows and features.

    Dates are parsed as datetime64. No filtering, re-splitting or target
    transformation is applied. This test split includes historical sales;
    it is separate from the competition's unlabeled test.csv.
    """
    frames = []
    for filename in SPLIT_FILES:
        path = Path(data_dir) / filename
        frame = pd.read_csv(path, parse_dates=["date"])
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: thiếu cột {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{path}: không có dữ liệu")
        frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
        if frame["date"].isna().any():
            raise ValueError(f"{path}: có ngày bị thiếu")
        frames.append(frame)

    train, validate, test = frames
    if not (train["date"].max() < validate["date"].min()
            and validate["date"].max() < test["date"].min()):
        raise ValueError("Các tập train, validate, test bị chồng lấn hoặc sai thứ tự thời gian")
    return train, validate, test


if __name__ == "__main__":
    for name, frame in zip(("train", "validate", "test"), load_splits()):
        print(f"{name}: {len(frame):,} dòng, "
              f"{frame['date'].min():%Y-%m-%d} đến {frame['date'].max():%Y-%m-%d}")

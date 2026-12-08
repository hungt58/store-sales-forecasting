"""Full-size synthetic files; no model execution or actual submission creation."""

from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.check_submission import (
    add_soft_checks, main, read_raw_history, validate_hard_checks,
)


def fixtures():
    pair = np.repeat(np.arange(1782), 16)
    day = np.tile(np.arange(16), 1782)
    stores = pair // 33 + 1
    families = np.array([f"F{i:02d}" for i in pair % 33])
    test = pd.DataFrame({"id": np.arange(3000888, 3000888+28512),
                         "date": pd.Timestamp("2017-08-16")+pd.to_timedelta(day, unit="D"),
                         "store_nbr": stores, "family": families})
    recent = test[["date", "store_nbr", "family"]].copy()
    recent["date"] = pd.Timestamp("2017-07-31")+pd.to_timedelta(day, unit="D")
    recent["sales"] = np.where(pair < 57, 0., (pair % 33+1)*(day % 7+1)).astype(float)
    forecast = np.where(pair < 57, 0., (pair % 33+1)*((9+day % 7) % 7+1)).astype(float)
    submission = pd.DataFrame({"id": test.id, "sales": forecast})
    template = submission.assign(sales=0.)
    zero_keys = {(i//33+1, f"F{i%33:02d}") for i in range(57)}
    return submission, template, test, recent, zero_keys


class CheckSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.submission, self.template, self.test, self.recent, self.zero_keys = fixtures()

    def check(self, frame=None):
        return validate_hard_checks(self.submission if frame is None else frame,
                                    self.template, self.test, self.zero_keys)

    def test_valid_full_size_and_exact_seasonal_naive_correlation(self):
        result = self.check()
        self.assertEqual(result.errors, [])
        add_soft_checks(result, self.recent)
        self.assertEqual(result.exit_code, 0)
        self.assertAlmostEqual(result.correlation, 1., places=12)
        self.assertEqual(len(result.top10), 10)
        self.assertTrue(result.top10.sales.is_monotonic_decreasing)
        self.assertAlmostEqual(result.statistics["zero_ratio"], 912/28512)
        self.assertFalse(result.warnings)

    def test_row_count_and_column_names(self):
        self.assertTrue(any("Số dòng" in e for e in self.check(self.submission.iloc[:-1]).errors))
        for bad in (self.submission.assign(extra=1), self.submission.rename(columns={"sales": "Sale"}),
                    self.submission[["sales", "id"]]):
            with self.subTest(columns=list(bad)):
                self.assertNotEqual(self.check(bad).exit_code, 0)

    def test_duplicate_missing_extra_and_ordered_ids(self):
        bad = self.submission.copy()
        bad.loc[1, "id"] = bad.loc[0, "id"]
        errors = self.check(bad).errors
        self.assertTrue(any("ID trùng" in e for e in errors))
        self.assertTrue(any("Thiếu" in e for e in errors))
        bad = self.submission.copy()
        bad.loc[1, "id"] = -999
        self.assertTrue(any("Thừa/sai" in e for e in self.check(bad).errors))
        self.assertTrue(any("Thứ tự" in e for e in self.check(self.submission.iloc[::-1]).errors))
        for value in (np.nan, np.inf, 3.5, "bad"):
            bad = self.submission.astype({"id": object})
            bad.loc[0, "id"] = value
            self.assertTrue(any("ID có" in e for e in self.check(bad).errors))

    def test_sales_nan_inf_negative_and_non_numeric_are_hard_errors(self):
        for value in (np.nan, np.inf, -np.inf, -1., "bad"):
            with self.subTest(value=value):
                bad = self.submission.astype({"sales": object})
                bad.loc[2000, "sales"] = value
                result = self.check(bad)
                self.assertEqual(result.exit_code, 1)
                add_soft_checks(result, self.recent)
                self.assertTrue(result.warnings)

    def test_zero_series_require_exact_zero_not_a_tolerance(self):
        bad = self.submission.copy()
        bad.loc[0, "sales"] = 1e-12
        self.assertTrue(any("Luật zero" in e for e in self.check(bad).errors))
        result = validate_hard_checks(self.submission, self.template, self.test,
                                      set(list(self.zero_keys)[:-1]))
        self.assertTrue(any("đúng 57" in e for e in result.errors))
        self.assertTrue(any("912 dòng" in e for e in result.errors))

    def test_family_shift_and_low_correlation_are_warnings_only(self):
        shifted = self.submission.copy()
        shifted["sales"] *= 2
        result = self.check(shifted)
        add_soft_checks(result, self.recent)
        self.assertEqual(result.exit_code, 0)
        self.assertTrue(any("Nhóm F" in w for w in result.warnings))
        shuffled = self.submission.copy()
        active = shuffled.sales.gt(0)
        values = shuffled.loc[active, "sales"].to_numpy().copy()
        np.random.default_rng(42).shuffle(values)
        shuffled.loc[active, "sales"] = values
        result = self.check(shuffled)
        add_soft_checks(result, self.recent)
        self.assertEqual(result.exit_code, 0)
        self.assertLess(result.correlation, .8)
        self.assertTrue(any("thấp hơn 0,8" in w for w in result.warnings))

    def test_constant_forecast_correlation_warns_instead_of_crashing(self):
        result = self.check(self.submission.assign(sales=0.))
        add_soft_checks(result, self.recent)
        self.assertEqual(result.exit_code, 0)
        self.assertIsNone(result.correlation)
        self.assertTrue(any("vector hằng" in w for w in result.warnings))

    def test_join_and_correlation_follow_ids_not_test_row_positions(self):
        order = np.random.default_rng(17).permutation(len(self.submission))
        result = validate_hard_checks(self.submission.iloc[order], self.template.iloc[order],
                                      self.test.iloc[::-1], self.zero_keys)
        add_soft_checks(result, self.recent)
        self.assertEqual(result.exit_code, 0)
        self.assertAlmostEqual(result.correlation, 1., places=12)

    def test_zero_reference_mean_does_not_divide_by_zero(self):
        recent = self.recent.copy()
        recent.loc[recent.family == "F32", "sales"] = 0
        result = self.check()
        add_soft_checks(result, recent)
        self.assertEqual(result.exit_code, 0)
        self.assertTrue(any("Nhóm F32" in w for w in result.warnings))

    def test_cli_exit_codes_and_history_discovery(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for filename, frame in (("submission.csv", self.submission),
                                     ("sample.csv", self.template), ("test.csv", self.test),
                                     ("history.csv", self.recent)):
                frame.to_csv(root/filename, index=False)
            zeros, recent = read_raw_history(root/"history.csv")
            self.assertEqual(zeros, self.zero_keys)
            self.assertEqual(len(recent), 28512)
            args = [str(root/"submission.csv"), "--sample", str(root/"sample.csv"),
                    "--test", str(root/"test.csv"), "--history", str(root/"history.csv")]
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(args), 0)
            self.assertIn("SUBMISSION OK", output.getvalue())
            self.assertIn("10 dòng", output.getvalue())
            broken = self.submission.copy()
            broken.loc[0, "sales"] = 1
            broken.to_csv(root/"submission.csv", index=False)
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(args), 1)
            self.assertIn("Luật zero", output.getvalue())
            self.assertNotIn("SUBMISSION OK", output.getvalue())
            (root/"submission.csv").unlink()
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(args), 1)
            self.assertIn("Không thể đọc", output.getvalue())


if __name__ == "__main__":
    unittest.main()

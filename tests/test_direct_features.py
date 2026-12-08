"""Causality and calendar-gap checks for the direct forecast features."""

import unittest

import numpy as np
import pandas as pd

from src.direct_features import DirectFeaturePanel, FEATURE_NAMES


def fixtures():
    rows = []
    for store, family in ((1, "FOOD"), (2, "BOOKS")):
        for i, day in enumerate(pd.date_range("2017-03-01", "2017-07-14")):
            if store == 2 and day == pd.Timestamp("2017-06-01"):
                continue
            rows.append({"date": day, "store_nbr": store, "family": family,
                         "sales": np.expm1((i+store)/20), "onpromotion": i % 3})
    train = pd.DataFrame(rows)
    future = pd.DataFrame([{"id": store*100+i, "date": day, "store_nbr": store,
                           "family": family, "onpromotion": i, "sales": 100.}
                          for store, family in ((1, "FOOD"), (2, "BOOKS"))
                          for i, day in enumerate(pd.date_range("2017-07-15", periods=16))])
    stores = pd.DataFrame({"store_nbr": [1, 2], "city": ["Quito", "Other"], "state": ["A", "B"]})
    holidays = pd.DataFrame([{"date": "2017-07-15", "type": "Holiday", "locale": "Local",
                             "locale_name": "Quito", "transferred": False}])
    return train, future, holidays, stores


class DirectFeatureTests(unittest.TestCase):
    def setUp(self):
        self.train, self.future, self.holidays, self.stores = fixtures()

    def panel(self, train=None, future=None):
        return DirectFeaturePanel(self.train if train is None else train,
                                  self.future if future is None else future,
                                  self.holidays, self.stores)

    def test_future_sales_never_change_features_even_for_horizon_8_or_16(self):
        origin = pd.Timestamp("2017-06-01")
        original = self.panel()
        changed = self.train.copy()
        changed.loc[changed.date > origin, "sales"] = 1e25
        future = self.future.copy()
        future["sales"] = 1e30
        perturbed = self.panel(changed, future)
        o = original.dates.get_loc(origin)
        a = original.features([0]*3, [o]*3, [1, 8, 16])
        b = perturbed.features([0]*3, [o]*3, [1, 8, 16])
        np.testing.assert_allclose(a, b, rtol=0, atol=0, equal_nan=True)
        self.assertTrue(np.isnan(original.logs[:, original.cutoff_index+1:]).all())

    def test_lags_rolls_and_target_weekday_use_only_observed_past(self):
        panel = self.panel()
        o = panel.dates.get_loc("2017-06-14")
        rows = panel.features([0,0,0], [o,o,o], [1,8,16])
        for lag in list(range(1,15))+[21,28]:
            self.assertAlmostEqual(rows[0,FEATURE_NAMES.index(f"lag_{lag}")], panel.logs[0,o+1-lag], places=6)
        for window in (7,14,28,56):
            expected = np.nanmean(panel.logs[0,o-window+1:o+1], dtype=np.float64)
            self.assertAlmostEqual(rows[0,FEATURE_NAMES.index(f"rolling_mean_{window}")], expected, places=6)
        col = FEATURE_NAMES.index("same_weekday_mean_4")
        for row, h in zip(rows, (1,8,16)):
            past_dates = o-((-h)%7)-7*np.arange(4)
            self.assertTrue((past_dates <= o).all())
            self.assertAlmostEqual(row[col], np.mean(panel.logs[0,past_dates], dtype=np.float64), places=6)
        self.assertEqual(rows[0,col], rows[1,col])
        self.assertEqual(rows[0,FEATURE_NAMES.index("is_payday_15")], 1)
        self.assertEqual(rows[2,FEATURE_NAMES.index("is_payday_month_end")], 1)

    def test_missing_calendar_day_stays_nan_not_a_shifted_source_row(self):
        panel = self.panel()
        s = panel.key_index[(2,"BOOKS")]
        o = panel.dates.get_loc("2017-06-02")
        row = panel.features([s],[o],[1])[0]
        self.assertTrue(np.isnan(row[FEATURE_NAMES.index("lag_2")]))
        self.assertTrue(np.isfinite(row[FEATURE_NAMES.index("lag_3")]))
        expected = np.nanmean(panel.logs[s,o-6:o+1], dtype=np.float64)
        self.assertAlmostEqual(row[FEATURE_NAMES.index("rolling_mean_7")], expected, places=6)

    def test_training_rows_all_end_at_or_before_cutoff(self):
        panel = self.panel()
        sequence = panel.training_sequence()
        target = sequence.origins.astype(np.int64)+sequence.horizons
        self.assertTrue((target <= panel.cutoff_index).all())
        self.assertTrue((sequence.origins >= panel.first_observation[sequence.series]).all())
        np.testing.assert_array_equal(sequence.labels, panel.logs[sequence.series,target])
        self.assertEqual(set(sequence.horizons), set(range(1,17)))
        self.assertEqual(sequence[:3].shape, (3,len(FEATURE_NAMES)))
        self.assertEqual(sequence[:3].dtype, np.float64)
        np.testing.assert_allclose(sequence[0],sequence[:3][0],equal_nan=True)
        with self.assertRaises(ValueError):
            panel.features([0],[panel.cutoff_index+1],[1])

    def test_future_covariates_and_categorical_ids(self):
        panel = self.panel()
        rows = panel.features([0,1], [panel.cutoff_index]*2, [1,1])
        self.assertEqual(rows[0,FEATURE_NAMES.index("is_holiday_local")], 1)
        self.assertEqual(rows[1,FEATURE_NAMES.index("is_holiday_local")], 0)
        self.assertEqual(rows[0,FEATURE_NAMES.index("is_payday_15")], 1)
        self.assertEqual(rows[0,FEATURE_NAMES.index("h")], 1)
        self.assertEqual(rows[1,FEATURE_NAMES.index("store_nbr")], 1)
        self.assertEqual(rows[0,FEATURE_NAMES.index("log_onpromotion")], 0)

if __name__ == "__main__":
    unittest.main()

"""Leakage and calendar invariants for the direct 90 -> 16 Dataset."""

import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import FUTURE_FEATURE_NAMES, SalesForecastDataset, category_ids


CUTOFF = pd.Timestamp("2016-12-24")


def fixtures():
    rows = []
    dates = pd.date_range("2016-08-01", "2017-02-10")
    for store, family, start in ((1, "FOOD", dates[0]), (2, "BOOKS", dates[0]),
                                  (52, "FOOD", pd.Timestamp("2016-12-20"))):
        for i, day in enumerate(dates):
            if day < start or day == pd.Timestamp("2016-12-25"):
                continue
            rows.append(dict(date=day, store_nbr=store, family=family,
                             sales=0.0 if day == start else float(i + store),
                             onpromotion=float(i % 4)))
    events = pd.DataFrame([
        ("2016-12-25", "Holiday", "National", "Ecuador", False),
        ("2016-12-25", "Holiday", "National", "Ecuador", False),
        ("2016-12-27", "Holiday", "Regional", "StateA", False),
        ("2016-12-28", "Holiday", "Local", "Quito", False),
        ("2016-12-29", "Event", "National", "Ecuador", False),
        ("2016-12-30", "Additional", "National", "Ecuador", False),
        ("2016-12-31", "Bridge", "National", "Ecuador", False),
        ("2017-01-01", "Holiday", "National", "Ecuador", False),
        ("2017-01-02", "Holiday", "National", "Ecuador", True),
        ("2017-01-03", "Transfer", "National", "Ecuador", False),
        ("2017-01-04", "Work Day", "National", "Ecuador", False),
    ], columns=["date", "type", "locale", "locale_name", "transferred"])
    stores = pd.DataFrame([(1, "Quito", "StateA"), (2, "Other", "StateB"),
                           (52, "Other", "StateA")], columns=["store_nbr", "city", "state"])
    return pd.DataFrame(rows), events, stores


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.data, self.holidays, self.stores = fixtures()

    def dataset(self, data=None, **kwargs):
        kwargs.setdefault("cutoffs", [CUTOFF])
        return SalesForecastDataset(self.data if data is None else data,
                                    self.holidays, self.stores, **kwargs)

    def sample(self, dataset, store=1, family="FOOD", cutoff=CUTOFF):
        for i, (s, d) in enumerate(zip(dataset.sample_series, dataset.sample_cutoff_indices)):
            if dataset.series_keys[s] == (store, family) and dataset.dates[d] == cutoff:
                return dataset[i]
        self.fail("Sample not found")

    def feature(self, sample, date, name):
        start = pd.Timestamp("1970-01-01") + pd.Timedelta(days=sample["cutoff_day"].item()+1)
        day = (pd.Timestamp(date) - start).days
        return sample["future_known"][day, FUTURE_FEATURE_NAMES.index(name)].item()

    def test_future_sales_cannot_change_past_or_normalization(self):
        original = self.sample(self.dataset())
        changed = self.data.copy()
        changed.loc[changed.date > CUTOFF, "sales"] = 1e24
        perturbed = self.sample(self.dataset(changed.sample(frac=1, random_state=42)))
        for key in ("past_sales", "past_mask", "mean", "scale", "future_known",
                    "future_known_mask", "store_id", "family_id", "past_days"):
            torch.testing.assert_close(original[key], perturbed[key], rtol=0, atol=0)
        self.assertFalse(torch.equal(original["target"], perturbed["target"]))
        self.assertTrue((original["past_days"] <= original["cutoff_day"]).all())
        self.assertTrue((original["future_days"] > original["cutoff_day"]).all())
        self.assertEqual(original["past_days"][-1], original["cutoff_day"])
        self.assertEqual(original["future_days"][0], original["cutoff_day"]+1)
        # Even removing all future rows cannot alter the historical window.
        history_only = self.sample(self.dataset(self.data[self.data.date <= CUTOFF]))
        for key in ("past_sales", "past_mask", "mean", "scale", "past_days"):
            torch.testing.assert_close(original[key], history_only[key], rtol=0, atol=0)

    def test_only_this_series_and_last_90_days_enter_statistics(self):
        sample = self.sample(self.dataset())
        mask = ((self.data.store_nbr == 1) & (self.data.family == "FOOD")
                & self.data.date.between(CUTOFF-pd.Timedelta(days=89), CUTOFF))
        logs = np.log1p(self.data.loc[mask].sort_values("date").sales.to_numpy())
        self.assertAlmostEqual(sample["mean"].item(), logs.mean(), places=6)
        self.assertAlmostEqual(sample["scale"].item(), logs.std(ddof=0), places=6)
        np.testing.assert_allclose(sample["past_sales"][:, 0], (logs-logs.mean())/logs.std(), atol=1e-6)
        changed = self.data.copy()
        changed.loc[(changed.date < CUTOFF-pd.Timedelta(days=89)) | (changed.store_nbr != 1), "sales"] = 1e25
        other = self.sample(self.dataset(changed))
        for key in ("past_sales", "mean", "scale"):
            torch.testing.assert_close(sample[key], other[key], rtol=0, atol=0)

    def test_statistics_are_recomputed_for_each_cutoff(self):
        later = CUTOFF + pd.Timedelta(days=20)
        dataset = self.dataset(cutoffs=[CUTOFF, later])
        a, b = self.sample(dataset), self.sample(dataset, cutoff=later)
        self.assertNotEqual(a["mean"].item(), b["mean"].item())
        selection = self.data.loc[(self.data.store_nbr == 1)
                                  & self.data.date.between(later-pd.Timedelta(days=89), later)]
        logs = np.log1p(selection.sales)
        self.assertAlmostEqual(b["mean"].item(), logs.mean(), places=6)
        self.assertAlmostEqual(b["scale"].item(), logs.std(ddof=0), places=6)

    def test_christmas_is_a_missing_calendar_day_not_forward_filled(self):
        cutoff = pd.Timestamp("2016-12-26")
        sample = self.sample(self.dataset(cutoffs=[cutoff]), cutoff=cutoff)
        self.assertEqual(int(sample["past_mask"].sum()), 89)
        self.assertFalse(sample["past_mask"][-2].item())
        self.assertEqual(sample["past_sales"][-2].item(), 0)
        self.assertTrue((sample["past_days"].diff() == 1).all())
        future = self.sample(self.dataset())
        self.assertFalse(future["target_mask"][0].item())
        self.assertEqual(future["target"][0].item(), 0)
        self.assertFalse(future["future_known_mask"][0, 0].item())
        self.assertEqual(self.feature(future, "2016-12-25", "is_holiday"), 1)
        self.assertTrue(future["future_known_mask"][0, 1:].all())

    def test_short_history_padding_excluded_from_statistics(self):
        sample = self.sample(self.dataset(), store=52)
        self.assertEqual(sample["past_sales"].shape, (90, 1))
        self.assertEqual(int(sample["past_mask"].sum()), 5)
        self.assertTrue((sample["past_sales"][:85] == 0).all())
        logs = np.log1p(self.data.loc[(self.data.store_nbr == 52) & (self.data.date <= CUTOFF)].sales)
        self.assertAlmostEqual(sample["mean"].item(), logs.mean(), places=6)
        self.assertAlmostEqual(sample["scale"].item(), logs.std(ddof=0), places=6)
        # A genuine observed zero is still marked True.
        self.assertTrue(sample["past_mask"][-5].item())
        restored = sample["past_sales"] * sample["scale"] + sample["mean"]
        np.testing.assert_allclose(restored[sample["past_mask"]], logs, atol=1e-6)

    def test_empty_or_constant_history_is_finite(self):
        cutoff = pd.Timestamp("2016-12-10")
        sample = self.sample(self.dataset(cutoffs=[cutoff]), store=52, cutoff=cutoff)
        self.assertFalse(sample["past_mask"].any())
        self.assertEqual(sample["mean"].item(), 0)
        self.assertEqual(sample["scale"].item(), 1)
        constant = self.data.copy()
        constant["sales"] = 0.0
        sample = self.sample(self.dataset(constant))
        self.assertTrue(torch.isfinite(sample["past_sales"]).all())
        self.assertEqual(sample["scale"].item(), 1)
        self.assertTrue((sample["past_sales"] == 0).all())

    def test_future_calendar_paydays_and_promotion(self):
        sample = self.sample(self.dataset())
        self.assertEqual(self.feature(sample, "2017-01-01", "is_jan1"), 1)
        self.assertEqual(self.feature(sample, "2017-01-02", "is_jan1"), 0)
        self.assertEqual(self.feature(sample, "2016-12-31", "is_payday_month_end"), 1)
        self.assertEqual(self.feature(sample, "2016-12-30", "is_payday_month_end"), 0)
        self.assertEqual(self.feature(sample, "2016-12-31", "day_of_month"), 31)
        self.assertEqual(self.feature(sample, "2016-12-26", "day_of_week"), 0)
        row = self.data.loc[(self.data.store_nbr == 1) & (self.data.date == "2016-12-26")].iloc[0]
        self.assertAlmostEqual(self.feature(sample, "2016-12-26", "log_onpromotion"), np.log1p(row.onpromotion), places=6)
        cutoff = pd.Timestamp("2017-01-14")
        later = self.sample(self.dataset(cutoffs=[cutoff]), cutoff=cutoff)
        self.assertEqual(self.feature(later, "2017-01-15", "is_payday_15"), 1)
        self.assertEqual(self.feature(later, "2017-01-16", "is_payday_15"), 0)

    def test_holiday_scopes_transfers_and_duplicates(self):
        dataset = self.dataset()
        q = self.sample(dataset)
        other = self.sample(dataset, store=2, family="BOOKS")
        regional = self.sample(dataset, store=52)
        for sample in (q, other, regional):
            self.assertEqual(self.feature(sample, "2016-12-25", "is_holiday_national"), 1)
            self.assertEqual(self.feature(sample, "2017-01-02", "is_holiday"), 0)
            self.assertEqual(self.feature(sample, "2017-01-03", "is_holiday"), 1)
            self.assertEqual(self.feature(sample, "2017-01-04", "is_work_day"), 1)
            self.assertEqual(self.feature(sample, "2017-01-04", "is_holiday"), 0)
            self.assertEqual(self.feature(sample, "2016-12-29", "is_holiday"), 0)
            for day in ("2016-12-30", "2016-12-31"):
                self.assertEqual(self.feature(sample, day, "is_holiday"), 1)
        self.assertEqual(self.feature(q, "2016-12-27", "is_holiday_regional"), 1)
        self.assertEqual(self.feature(regional, "2016-12-27", "is_holiday_regional"), 1)
        self.assertEqual(self.feature(other, "2016-12-27", "is_holiday"), 0)
        self.assertEqual(self.feature(q, "2016-12-28", "is_holiday_local"), 1)
        self.assertEqual(self.feature(regional, "2016-12-28", "is_holiday_local"), 0)

    def test_unlabeled_future_and_target_inverse_transform(self):
        full = self.sample(self.dataset())
        restored = full["target"] * full["scale"] + full["mean"]
        torch.testing.assert_close(restored[full["target_mask"]],
                                   full["target_log_sales"][full["target_mask"]], rtol=1e-6, atol=1e-6)
        data = self.data.copy()
        data.loc[data.date > CUTOFF, "sales"] = np.nan
        sample = self.sample(self.dataset(data))
        self.assertFalse(sample["target_mask"].any())
        self.assertTrue((sample["target"] == 0).all())
        torch.testing.assert_close(full["past_sales"], sample["past_sales"])
        torch.testing.assert_close(full["future_known"], sample["future_known"])

    def test_batch_shapes_and_reusable_embedding_ids(self):
        store_ids, family_ids = category_ids(self.data[self.data.date <= CUTOFF])
        dataset = self.dataset(store_to_id=store_ids, family_to_id=family_ids)
        batch = next(iter(DataLoader(dataset, batch_size=3)))
        for name, shape in {"past_sales": (3, 90, 1), "past_mask": (3, 90, 1),
                            "future_known": (3, 16, 11), "future_known_mask": (3, 16, 11),
                            "target": (3, 16, 1), "target_mask": (3, 16, 1),
                            "mean": (3, 1), "scale": (3, 1), "store_id": (3,),
                            "family_id": (3,), "past_days": (3, 90), "future_days": (3, 16)}.items():
            self.assertEqual(tuple(batch[name].shape), shape)
        self.assertEqual(batch["store_id"].dtype, torch.long)
        self.assertEqual(batch["family_id"].dtype, torch.long)
        for key in ("past_sales", "future_known", "target", "mean", "scale"):
            self.assertTrue(torch.isfinite(batch[key]).all())
        self.assertEqual(batch["store_id"].tolist(), [store_ids[1], store_ids[2], store_ids[52]])

    def test_automatic_cutoffs_keep_all_targets_inside_training_dates(self):
        frame = self.data[self.data.date <= CUTOFF]
        dataset = self.dataset(frame, cutoffs=None, stride=13)
        for i in range(len(dataset)):
            sample = dataset[i]
            last_day = (CUTOFF-pd.Timestamp("1970-01-01")).days
            self.assertLessEqual(sample["future_days"][-1].item(), last_day)
        self.assertNotIn(52, [dataset.series_keys[s][0] for s in dataset.sample_series])
        # Store 52 has only 5 rows here: explicit cutoffs still permit padded inference.
        padded = self.sample(self.dataset(frame), store=52)
        self.assertEqual(int(padded["past_mask"].sum()), 5)

    def test_duplicates_invalid_values_and_unknown_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Trùng khóa"):
            self.dataset(pd.concat([self.data, self.data.iloc[:1]]))
        bad = self.data.copy()
        bad.loc[0, "sales"] = -1
        with self.assertRaisesRegex(ValueError, "sales"):
            self.dataset(bad)
        with self.assertRaisesRegex(ValueError, "danh mục"):
            self.dataset(store_to_id={1: 0})


if __name__ == "__main__":
    unittest.main()

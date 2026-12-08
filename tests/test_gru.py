"""Check calendar gaps, split isolation and training/inference behavior."""

import unittest

import numpy as np
import pandas as pd
import torch

from src.features import FEATURE_NAMES, build_panel
from src.models import SalesGRU
from src.train_gru import WindowDataset, recursive_forecast, score


def sample_frames():
    frames = []
    for days in (("2017-01-01", "2017-01-02", "2017-01-04", "2017-01-05"),
                 ("2017-01-06", "2017-01-07"), ("2017-01-08", "2017-01-09")):
        rows = []
        for store in (1, 2):
            for day in days:
                rows.append(dict(id=len(rows), date=pd.Timestamp(day), store_nbr=store,
                                 family="FOOD", sales=float(store * 10), onpromotion=store,
                                 is_jan1=int(day == "2017-01-01"),
                                 is_jan2=int(day == "2017-01-02")))
        frames.append(pd.DataFrame(rows))
    return frames


class GRUTests(unittest.TestCase):
    def test_calendar_gaps_and_windows(self):
        panel = build_panel(*sample_frames())
        self.assertTrue(np.isnan(panel.log_sales[:, 2]).all())
        self.assertTrue((panel.features[:, 2, :2] == 0).all())
        dataset = WindowDataset(panel, 2)
        self.assertEqual(len(dataset), 4)
        for index in range(len(dataset)):
            history, current, store, family, target, scale = dataset[index]
            self.assertEqual(history.shape, (2, len(FEATURE_NAMES)))
            self.assertEqual(current.shape, (len(FEATURE_NAMES)-2,))
            self.assertEqual(store, dataset.series[index])
            self.assertTrue(np.isfinite(history).all())
            self.assertLess(dataset.days[index], panel.train_end)

    def test_scalers_and_forecasts_ignore_future_targets(self):
        frames = sample_frames()
        first = build_panel(*frames)
        frames[1]["sales"] = 999999.0
        frames[2]["sales"] = 123456.0
        second = build_panel(*frames)
        np.testing.assert_array_equal(first.mean, second.mean)
        np.testing.assert_array_equal(first.scale, second.scale)
        np.testing.assert_array_equal(first.features[:, :first.train_end],
                                      second.features[:, :second.train_end])
        torch.manual_seed(1)
        model = SalesGRU(2, 1, len(FEATURE_NAMES), hidden_size=8)
        a = recursive_forecast(model, first, first.train_end, first.validation_end, 2, "cpu")
        b = recursive_forecast(model, second, second.train_end, second.validation_end, 2, "cpu")
        np.testing.assert_array_equal(a[:, first.train_end:first.validation_end],
                                      b[:, second.train_end:second.validation_end])
        metric, predictions = score(frames[1], first, a)
        self.assertEqual(len(predictions), len(frames[1]))
        self.assertTrue(np.isfinite(metric))
        # Test labels cannot affect any prediction at the test origin, either.
        frames = sample_frames()
        frames[2]["sales"] *= 1000
        changed_test = build_panel(*frames)
        a = recursive_forecast(model, first, first.validation_end, len(first.dates), 2, "cpu")
        b = recursive_forecast(model, changed_test, first.validation_end, len(first.dates), 2, "cpu")
        np.testing.assert_array_equal(a[:, first.validation_end:], b[:, first.validation_end:])

    def test_backward_updates_gru_parameters(self):
        panel = build_panel(*sample_frames())
        batch = next(iter(torch.utils.data.DataLoader(WindowDataset(panel, 2), batch_size=4)))
        x, current, store, family, target, scale = batch
        model = SalesGRU(2, 1, len(FEATURE_NAMES), hidden_size=8)
        before = model.gru.weight_ih_l0.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        loss = (((model(x, current, store, family) - target) * scale) ** 2).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(model.gru.weight_ih_l0.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(before, model.gru.weight_ih_l0))

    def test_duplicate_rows_are_rejected(self):
        frames = sample_frames()
        frames[0] = pd.concat([frames[0], frames[0].iloc[:1]])
        with self.assertRaisesRegex(ValueError, "Trùng khóa"):
            build_panel(*frames)


if __name__ == "__main__":
    unittest.main()

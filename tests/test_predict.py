"""Inference-only tests: Dataset reuse, zero routing, ordering and fail-closed gate."""

from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.dataset import FUTURE_FEATURE_NAMES
from src.model import EncoderDecoderGRU, predict_batch
from src.predict import PipelineError, align_submission, predict_forecast, run, run_self_check


class PredictTests(unittest.TestCase):
    def test_zero_series_never_enters_model_and_future_sales_are_ignored(self):
        cutoff = pd.Timestamp("2017-07-30")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pd.DataFrame({"store_nbr": [1, 2, 3], "city": ["A"]*3, "state": ["B"]*3}).to_csv(root/"stores.csv", index=False)
            pd.DataFrame(columns=["date", "type", "locale", "locale_name", "transferred"]).to_csv(root/"holidays_events.csv", index=False)
            model = EncoderDecoderGRU(3, 2)
            checkpoint = root/"best_gru.pt"
            torch.save({"architecture": "EncoderDecoderGRU", "lookback": 90, "horizon": 16,
                        "future_feature_names": list(FUTURE_FEATURE_NAMES),
                        "model_args": {"n_stores": 3, "n_families": 2},
                        "model_state_dict": model.state_dict(), "store_to_id": {1: 0, 2: 1, 3: 2},
                        "family_to_id": {"FOOD": 0, "BOOKS": 1}}, checkpoint)
            history = pd.DataFrame([
                {"date": day, "store_nbr": store, "family": family,
                 "sales": 10. if day <= cutoff else 1e20, "onpromotion": 0}
                for store, family in ((1, "FOOD"), (2, "BOOKS"))
                for day in pd.date_range(cutoff-pd.Timedelta(days=10), cutoff+pd.Timedelta(days=3))
            ])
            future = pd.DataFrame([
                {"id": s*16+i, "date": day, "store_nbr": store, "family": family,
                 "sales": 1e25, "onpromotion": 0}
                for s, (store, family) in enumerate(((1, "FOOD"), (2, "BOOKS"), (3, "FOOD")))
                for i, day in enumerate(pd.date_range(cutoff+pd.Timedelta(days=1), periods=16))
            ])
            seen = []
            def checked_forward(model, batch):
                seen.extend(batch["store_id"].tolist())
                self.assertFalse(batch["target_mask"].any())
                self.assertTrue((batch["past_days"] <= batch["cutoff_day"][:, None]).all())
                self.assertTrue(torch.allclose(batch["mean"], torch.log1p(torch.tensor(10.)).expand(2, 1)))
                return predict_batch(model, batch)
            with patch("src.predict.RAW", root), patch("src.predict.predict_batch", side_effect=checked_forward), redirect_stdout(io.StringIO()):
                a, summary = predict_forecast(checkpoint, history, future, cutoff, {(3, "FOOD")})
                changed = future.copy()
                changed["sales"] = 0
                b, _ = predict_forecast(checkpoint, history, changed, cutoff, {(3, "FOOD")})
            self.assertNotIn(2, seen)
            self.assertEqual(summary["model_series"], 2)
            self.assertEqual(summary["zero_series"], 1)
            self.assertTrue(a.loc[a.store_nbr == 3, "sales"].eq(0).all())
            np.testing.assert_array_equal(a.sales, b.sales)
            self.assertEqual(len(a), 48)

    def test_template_order_is_preserved_and_invalid_ids_rejected(self):
        predictions = pd.DataFrame({"id": [3, 5, 7], "sales": [30., 50., 70.]})
        template = pd.DataFrame({"id": [7, 3, 5], "sales": [0, 0, 0]})
        actual = align_submission(predictions, template)
        self.assertEqual(actual.columns.tolist(), ["id", "sales"])
        self.assertEqual(actual.id.tolist(), [7, 3, 5])
        self.assertEqual(actual.sales.tolist(), [70., 30., 50.])
        with self.assertRaises(PipelineError):
            align_submission(predictions.iloc[:2], template)
        with self.assertRaises(PipelineError):
            align_submission(pd.concat([predictions, predictions.iloc[:1]]), template)

    def test_incomplete_final_checkpoint_is_rejected_before_model_inference(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/"gru_final.pt"
            torch.save({"training_status": "running"}, path)
            with patch("src.predict.predict_batch") as forward:
                with self.assertRaisesRegex(PipelineError, "chưa hoàn tất"):
                    predict_forecast(path, pd.DataFrame(), pd.DataFrame(), "2017-08-15", set())
                forward.assert_not_called()
                torch.save({"training_status": "completed", "training_cutoff": "2017-08-15"}, path)
                with self.assertRaisesRegex(PipelineError, "sau cutoff"):
                    predict_forecast(path, pd.DataFrame(), pd.DataFrame(), "2017-07-30", set())
                forward.assert_not_called()

    def test_failed_self_check_cannot_write_submission_or_predict_final(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)/"submission.csv"
            args = SimpleNamespace(cutoff="2017-08-15", checkpoint=Path("missing"), output=output)
            with patch("src.predict.run_self_check", side_effect=PipelineError("mismatch")), patch("src.predict.predict_forecast") as predictor:
                with self.assertRaisesRegex(PipelineError, "mismatch"):
                    run(args)
                predictor.assert_not_called()
                self.assertFalse(output.exists())

    def test_real_self_check_gate_calls_shared_predict_and_uses_strict_tolerance(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            future = pd.DataFrame({"id": [1, 2], "sales": [0., 0.]})
            summary = {"model_series": 1782, "zero_series": 0, "rows": 2,
                       "forecast_start": "2017-07-31", "forecast_end": "2017-08-15"}
            with patch("src.predict.REFERENCE_DIR", root), patch("src.predict.load_history", return_value=(pd.DataFrame(), {})), patch("src.predict.load_future", return_value=future), patch("src.predict.zero_series_policy") as zero_policy, redirect_stdout(io.StringIO()):
                for rmsle_value, should_pass in ((.4381, True), (.4383, False)):
                    predicted = pd.DataFrame({"id": [1, 2], "sales": np.expm1([rmsle_value]*2)})
                    with patch("src.predict.predict_forecast", return_value=(predicted, summary)) as predictor:
                        if should_pass:
                            report = run_self_check(root)
                            self.assertTrue(report["passed"])
                            self.assertFalse(report["zero_rule_enabled"])
                        else:
                            with self.assertRaisesRegex(PipelineError, "không đạt"):
                                run_self_check(root)
                        predictor.assert_called_once()
                        self.assertEqual(predictor.call_args.args[-1], set())
                zero_policy.assert_not_called()


if __name__ == "__main__":
    unittest.main()

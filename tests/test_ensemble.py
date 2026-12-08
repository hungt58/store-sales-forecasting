"""Log aggregation and strict validation-before-final gate; no real training."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.ensemble import mean_log_forecasts, sales_from_logs
from src.train_ensemble import digest, run_stage, summarize_validation, train_seed


class EnsembleTests(unittest.TestCase):
    def test_average_raw_logs_before_expm1_and_clipping(self):
        raw = np.array([[-1., 1.], [1., 3.]])
        mean = mean_log_forecasts(raw)
        np.testing.assert_allclose(mean, [0., 2.])
        np.testing.assert_allclose(sales_from_logs(mean), [0., np.expm1(2.)])
        self.assertNotEqual(sales_from_logs(mean)[0], sales_from_logs(raw).mean(axis=0)[0])
        for bad in (np.array([]), np.array([[np.nan]]), np.array([[np.inf]])):
            with self.assertRaises(ValueError):
                mean_log_forecasts(bad)

    def summarize(self, errors):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/"src").mkdir()
            (root/"src/predict.py").write_text("unchanged")
            (root/"submission.csv").write_text("unchanged")
            folder = root/"models/ensemble_val"
            folder.mkdir(parents=True)
            for seed, error in enumerate(errors, 1):
                output = folder/f"seed_{seed}"
                output.mkdir()
                frame = pd.DataFrame({"id": [1, 2, 3], "date": ["2017-07-15"]*3,
                                      "store_nbr": [1]*3, "family": ["FOOD"]*3,
                                      "sales": [np.expm1(1.)]*3, "zero_rule": [False]*3,
                                      "raw_log_prediction": [1.+error]*3})
                frame.to_csv(output/"validation_predictions.csv", index=False)
                (output/"validation_metrics.json").write_text(json.dumps(
                    {"seed": seed, "epoch": 3, "validation_rmsle": abs(error)}))
            manifest = {"minimum_relative_improvement": .01,
                        "predict_source_sha256": digest(root/"src/predict.py"),
                        "existing_submission_sha256": digest(root/"submission.csv")}
            with patch("src.train_ensemble.ROOT", root), redirect_stdout(io.StringIO()):
                return summarize_validation(folder, manifest, 1.)

    def test_compare_against_best_seed_not_average_seed(self):
        report = self.summarize([.1, .2, .3, -.4, .31])
        self.assertAlmostEqual(report["ensemble_rmsle"], .102)
        self.assertAlmostEqual(report["best_seed_rmsle"], .1)
        self.assertFalse(report["eligible_for_final"])
        self.assertEqual(report["best_seed"], 1)

    def test_clear_improvement_passes_frozen_gate(self):
        report = self.summarize([.1, .2, .3, -.4, -.31])
        self.assertAlmostEqual(report["ensemble_rmsle"], .022)
        self.assertTrue(report["eligible_for_final"])
        self.assertGreaterEqual(report["relative_improvement_over_best_seed"], .01)

    def test_failed_validation_gate_cannot_start_final_jobs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root/"models/ensemble_val"
            folder.mkdir(parents=True)
            (folder/"metrics.json").write_text(json.dumps(
                {"eligible_for_final": False, "relative_improvement_over_best_seed": .001}))
            with patch("src.train_ensemble.ROOT", root), patch("src.train_ensemble.ProcessPoolExecutor") as pool:
                with self.assertRaisesRegex(ValueError, "chưa vượt rõ rệt"):
                    run_stage("final")
                pool.assert_not_called()
                self.assertFalse((root/"models/ensemble_final").exists())

    def test_validation_seed_uses_only_training_split(self):
        with patch("src.train_ensemble.train_final", return_value={}) as trainer:
            with patch("src.train_ensemble.evaluate_seed", return_value={"seed": 3}):
                train_seed(3, "val")
        args, kwargs = trainer.call_args
        self.assertEqual(args[0].name, "train_split.csv")
        self.assertEqual(args[1], 1265907)
        self.assertEqual(kwargs["seed"], 3)
        self.assertEqual(kwargs["training_end"], "2017-07-14")


if __name__ == "__main__":
    unittest.main()

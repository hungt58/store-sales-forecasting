"""Model data flow, log-space objective, naive-7 and checkpoint gate tests."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

from src.dataset import FUTURE_FEATURE_NAMES
from src.evaluate_validation import evaluate_validation
from src.model import EncoderDecoderGRU, predict_batch
from src.train import log_predictions, masked_log_mse, run, seasonal_naive


def batch_fixture():
    torch.manual_seed(42)
    return {
        "past_sales": torch.randn(3, 90, 1),
        "past_mask": torch.ones(3, 90, 1, dtype=torch.bool),
        "future_known": torch.randn(3, 16, len(FUTURE_FEATURE_NAMES)),
        "future_known_mask": torch.ones(3, 16, len(FUTURE_FEATURE_NAMES), dtype=torch.bool),
        "store_id": torch.tensor([0, 1, 2]), "family_id": torch.tensor([0, 1, 0]),
        "mean": torch.tensor([[1.], [2.], [3.]]), "scale": torch.tensor([[.5], [2.], [3.]]),
        "target_log_sales": torch.rand(3, 16, 1),
        "target_mask": torch.ones(3, 16, 1, dtype=torch.bool),
    }


class ModelTrainingTests(unittest.TestCase):
    def test_shapes_and_both_grus_receive_gradients(self):
        batch = batch_fixture()
        model = EncoderDecoderGRU(3, 2, hidden_size=8)
        prediction = predict_batch(model, batch)
        self.assertEqual(tuple(prediction.shape), (3, 16, 1))
        loss = masked_log_mse(log_predictions(prediction, batch),
                              batch["target_log_sales"], batch["target_mask"])
        loss.backward()
        for parameter in (model.encoder.weight_ih_l0, model.decoder.weight_ih_l0,
                          model.store_embedding.weight, model.family_embedding.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertGreater(model.input_dropout.p, 0)

    def test_labels_and_masked_values_cannot_enter_forward(self):
        batch = batch_fixture()
        batch["past_mask"][:, :50] = False
        batch["future_known_mask"][:, :, 0] = False
        model = EncoderDecoderGRU(3, 2, hidden_size=8).eval()
        original = predict_batch(model, batch)
        changed = {name: value.clone() for name, value in batch.items()}
        changed["target_log_sales"].fill_(1e20)
        changed["past_sales"][:, :50] = 1e20
        changed["future_known"][:, :, 0] = 1e20
        torch.testing.assert_close(original, predict_batch(model, changed), rtol=0, atol=0)

    def test_loss_is_mse_in_raw_log_units_and_excludes_missing_targets(self):
        batch = batch_fixture()
        normalized = torch.zeros(3, 16, 1)
        predicted = log_predictions(normalized, batch)
        batch["target_log_sales"].zero_()
        batch["target_mask"][2] = False
        batch["target_log_sales"][2] = float("nan")
        loss = masked_log_mse(predicted, batch["target_log_sales"], batch["target_mask"])
        self.assertAlmostEqual(loss.item(), (1**2 + 2**2)/2)
        with self.assertRaisesRegex(ValueError, "không có nhãn"):
            masked_log_mse(predicted, batch["target_log_sales"], torch.zeros_like(batch["target_mask"]))

    def test_seasonal_naive_repeats_same_last_week_without_future_labels(self):
        batch = batch_fixture()
        batch["mean"].zero_()
        batch["scale"].fill_(1)
        batch["past_sales"][:, -7:, 0] = torch.arange(1, 8).float()
        expected = torch.tensor([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2]).float()
        torch.testing.assert_close(seasonal_naive(batch)[0, :, 0], expected)
        batch["target_log_sales"].fill_(1e24)
        torch.testing.assert_close(seasonal_naive(batch)[0, :, 0], expected)
        batch["past_mask"][:, -7] = False
        actual = seasonal_naive(batch)
        self.assertEqual(actual[0, 0, 0].item(), 0)
        self.assertEqual(actual[0, 7, 0].item(), 0)
        self.assertEqual(actual[0, 14, 0].item(), 0)

    def test_train_checkpoint_reload_and_failure_gate_without_test_file(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dates = pd.date_range("2017-02-01", periods=45)
            rows = []
            for store in (1, 2):
                for day in dates:
                    rows.append({"id": len(rows), "date": day, "store_nbr": store,
                                 "family": "FOOD" if store == 1 else "BOOKS", "sales": float(10 * store),
                                 "onpromotion": 0, "is_jan1": 0, "is_jan2": 0})
            frame = pd.DataFrame(rows)
            frame[frame.date <= dates[28]].to_csv(root / "train_split.csv", index=False)
            frame[frame.date > dates[28]].to_csv(root / "validate_split.csv", index=False)
            pd.DataFrame({"store_nbr": [1, 2], "city": ["A", "B"], "state": ["C", "D"]}).to_csv(root / "stores.csv", index=False)
            pd.DataFrame(columns=["date", "type", "locale", "locale_name", "transferred"]).to_csv(root / "holidays_events.csv", index=False)
            args = SimpleNamespace(data_dir=root, output_dir=root/"models", epochs=1, patience=1,
                                   batch_size=16, hidden_size=8, embedding_size=4, num_layers=1,
                                   dropout=.15, learning_rate=.001, clip_grad=1., stride=7,
                                   seed=42, threads=1, device="cpu", lr_scheduler="plateau",
                                   lr_patience=0, lr_factor=.5, min_lr=1e-6)
            with redirect_stdout(io.StringIO()) as captured:
                result = run(args)
            # Constant series have an exact naive baseline of zero: GRU cannot beat it.
            self.assertEqual(result["baseline_validation_rmsle"], 0)
            self.assertEqual(result["status"], "failed_baseline_gate")
            self.assertIn("FAIL", captured.getvalue())
            self.assertEqual(len(result["history"]), 1)
            self.assertEqual(result["validation_targets"], 32)
            checkpoint = torch.load(root/"models/best_gru.pt", weights_only=False)
            model = EncoderDecoderGRU(**checkpoint["model_args"])
            model.load_state_dict(checkpoint["model_state_dict"])
            self.assertEqual(checkpoint["architecture"], "EncoderDecoderGRU")
            self.assertIsNotNone(checkpoint["scheduler_state_dict"])
            self.assertIn("train_loss_mse", result["history"][0])
            self.assertEqual(result["history"][0]["learning_rate"], .001)
            self.assertEqual(json.loads((root/"models/metrics.json").read_text())["status"], "failed_baseline_gate")
            self.assertEqual(len(pd.read_csv(root/"models/validate_predictions.csv")), 32)
            # Reintroduce zero targets for a store/family pair absent from train,
            # while reusing the known store and family embedding vocabularies.
            validation = frame[frame.date > dates[28]].copy()
            extra = validation[validation.store_nbr == 2].copy()
            extra["family"] = "FOOD"
            extra["sales"] = 0.0
            extra["id"] += 1000
            full_validation = pd.concat([validation, extra], ignore_index=True)
            path = root / "validation_with_zeros.csv"
            full_validation.to_csv(path, index=False)
            with redirect_stdout(io.StringIO()):
                scored = evaluate_validation(root/"models/best_gru.pt", path,
                                             data_dir=root, threads=1, batch_size=16)
            self.assertEqual(scored["observed_targets"], 48)
            self.assertEqual(scored["by_target_group"]["zeros"]["rows"], 16)
            self.assertEqual(scored["by_target_group"]["positive"]["rows"], 32)
            self.assertEqual(scored["baseline_rmsle"], 0)

    def test_plateau_reduces_learning_rate_only_after_stagnation(self):
        model = EncoderDecoderGRU(3, 2, hidden_size=8)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=.5, patience=2, threshold=0, threshold_mode="abs")
        for score in (.4, .41, .42):
            scheduler.step(score)
        self.assertEqual(optimizer.param_groups[0]["lr"], 5e-4)
        scheduler.step(.43)
        self.assertEqual(optimizer.param_groups[0]["lr"], 2.5e-4)
        scheduler.step(.39)
        self.assertEqual(optimizer.param_groups[0]["lr"], 2.5e-4)


if __name__ == "__main__":
    unittest.main()

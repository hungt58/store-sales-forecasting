"""MLP scaling causality, missing inputs, embeddings and full-zero evaluation."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from src.direct_features import FEATURE_NAMES, DirectFeaturePanel
from src.mlp import DirectMLP, DirectMLPDataset, NUMERIC_COLUMNS, NumericStandardizer, embedding_ids, predict_mlp_batch
from src.train_mlp import blend_grid, evaluate_mlp, fit_scaler, rmsle_logs
from tests.test_direct_features import fixtures


class MLPTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_normalization_fit_uses_train_only_even_if_future_sales_and_promotions_change(self):
        train, future, holidays, stores = fixtures()
        original = DirectFeaturePanel(train, future, holidays, stores)
        changed = future.copy()
        changed["sales"], changed["onpromotion"] = 1e25, 1e30
        perturbed = DirectFeaturePanel(train, changed, holidays, stores)
        a = fit_scaler(original.training_sequence(), chunk_size=511)
        b = fit_scaler(perturbed.training_sequence(), chunk_size=511)
        np.testing.assert_array_equal(a.count, b.count)
        np.testing.assert_array_equal(a.mean, b.mean)
        np.testing.assert_array_equal(a.scale, b.scale)
        before = a.state()
        _, raw_valid = perturbed.validation_rows(changed)
        self.assertTrue(np.isfinite(a.transform(raw_valid)).all())
        self.assertEqual(before, a.state())
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            a.update(raw_valid)

    def test_scaler_matches_training_population_and_imputes_missing_with_train_mean(self):
        raw = np.zeros((3, len(FEATURE_NAMES)), dtype=np.float64)
        raw[:, NUMERIC_COLUMNS[0]] = [1, 3, np.nan]
        raw[:, NUMERIC_COLUMNS[1]] = 5
        scaler = NumericStandardizer()
        scaler.update(raw[:1])
        scaler.update(raw[1:])
        scaler.finalize()
        self.assertEqual(scaler.count[0], 2)
        self.assertEqual(scaler.mean[0], 2)
        self.assertEqual(scaler.scale[0], 1)
        self.assertEqual(scaler.scale[1], 1)
        np.testing.assert_array_equal(scaler.transform(raw)[:, 0], [-1, 1, 0])
        restored = NumericStandardizer.from_state(scaler.state())
        np.testing.assert_array_equal(restored.transform(raw), scaler.transform(raw))
        invalid = raw.copy()
        invalid[0, NUMERIC_COLUMNS[0]] = np.inf
        with self.assertRaises(ValueError):
            restored.transform(invalid)

    def test_existing_feature_order_horizon_ids_and_dataset_batch(self):
        train, future, holidays, stores = fixtures()
        panel = DirectFeaturePanel(train, future, holidays, stores)
        seq = panel.training_sequence()
        raw = seq[[0, len(seq)-1]]
        scaler = fit_scaler(seq)
        identities = embedding_ids(raw)
        self.assertEqual(identities[0, 2], 0)
        self.assertEqual(identities[1, 2], 15)
        np.testing.assert_array_equal(identities[:, 0], raw[:, FEATURE_NAMES.index("store_nbr")])
        data = DirectMLPDataset(scaler.transform(raw), identities, np.array([1., 2.]))
        batch = data[np.array([0, 1])]
        self.assertEqual(batch["numeric"].shape, (2, 32))
        self.assertEqual(batch["identities"].dtype, torch.int64)
        self.assertEqual(batch["labels"].shape, (2,))

    def test_architecture_embedding_gradients_and_labels_never_enter_forward(self):
        torch.manual_seed(42)
        model = DirectMLP(3, 4)
        batch = {"numeric": torch.randn(4, 32),
                 "identities": torch.tensor([[0,0,0],[1,1,1],[2,2,2],[0,3,15]]),
                 "labels": torch.rand(4)}
        output = predict_mlp_batch(model, batch)
        self.assertEqual(output.shape, (4,))
        torch.nn.functional.mse_loss(output, batch["labels"]).backward()
        for emb in (model.store_embedding, model.family_embedding, model.horizon_embedding):
            self.assertTrue(torch.isfinite(emb.weight.grad).all())
            self.assertGreater(emb.weight.grad.abs().sum().item(), 0)
        linears = [m for m in model.network if isinstance(m, torch.nn.Linear)]
        self.assertEqual([m.out_features for m in linears], [256,128,64,1])
        self.assertEqual([m.p for m in model.network if isinstance(m, torch.nn.Dropout)], [.2]*3)
        model.eval()
        reference = predict_mlp_batch(model, batch)
        batch["labels"].fill_(1e30)
        torch.testing.assert_close(reference, predict_mlp_batch(model, batch), rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"model.pt"
            torch.save(model.state_dict(), path)
            loaded = DirectMLP(3, 4).eval()
            loaded.load_state_dict(torch.load(path, weights_only=False))
            torch.testing.assert_close(reference, predict_mlp_batch(loaded, batch), rtol=0, atol=0)

    def test_validation_denominator_includes_zero_rule_and_blend_uses_raw_logs(self):
        class Constant(torch.nn.Module):
            def forward(self, numeric, identities):
                return torch.ones(len(numeric))
        data = DirectMLPDataset(np.zeros((2,32)), np.zeros((2,3)), np.zeros(2))
        score, logs = evaluate_mlp(Constant(), data, np.array([0,2]), np.zeros(3))
        self.assertAlmostEqual(score, np.sqrt(2/3))
        np.testing.assert_array_equal(logs, [1,0,1])
        # Mean raw logs cancels a negative model log before any clipping.
        labels = np.array([0., np.expm1(2)])
        gru, mlp = np.array([-1., 3.]), np.array([1., 1.])
        grid = blend_grid(labels, gru, mlp)
        self.assertEqual(len(grid), 11)
        self.assertEqual(grid[0]["rmsle"], rmsle_logs(labels, mlp))
        self.assertEqual(grid[-1]["rmsle"], rmsle_logs(labels, gru))
        self.assertEqual(grid[5]["rmsle"], 0)


if __name__ == "__main__":
    unittest.main()

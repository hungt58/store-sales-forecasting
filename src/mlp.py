"""MLP and train-only numeric scaling for the existing direct feature panel.

Feature engineering is exclusively delegated to src.direct_features. Missing
numeric values are imputed with the fitted training mean (zero in z units).
Store, family and horizon are embedding IDs, never numeric scaler inputs.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from src.direct_features import FEATURE_NAMES


ID_NAMES = ("store_nbr", "family", "h")
NUMERIC_NAMES = tuple(name for name in FEATURE_NAMES if name not in ID_NAMES)
NUMERIC_COLUMNS = [FEATURE_NAMES.index(name) for name in NUMERIC_NAMES]
ID_COLUMNS = [FEATURE_NAMES.index(name) for name in ID_NAMES]


class NumericStandardizer:
    """Population statistics over observed training features, fitted in batches."""

    def __init__(self):
        size = len(NUMERIC_NAMES)
        self.count = np.zeros(size, dtype=np.int64)
        self.total = np.zeros(size, dtype=np.float64)
        self.squared_total = np.zeros(size, dtype=np.float64)
        self.mean = self.scale = None

    def update(self, features):
        if self.mean is not None:
            raise RuntimeError("Scaler is frozen; validation cannot update it")
        values = np.asarray(features, dtype=np.float64)[:, NUMERIC_COLUMNS]
        if np.isinf(values).any():
            raise ValueError("Infinite numeric features")
        valid = np.isfinite(values)
        observed = np.where(valid, values, 0.)
        self.count += valid.sum(axis=0)
        self.total += observed.sum(axis=0, dtype=np.float64)
        self.squared_total += np.square(observed).sum(axis=0, dtype=np.float64)

    def finalize(self):
        self.mean = np.divide(self.total, self.count, out=np.zeros_like(self.total), where=self.count > 0)
        second = np.divide(self.squared_total, self.count, out=np.zeros_like(self.total), where=self.count > 0)
        std = np.sqrt(np.maximum(second-self.mean**2, 0.))
        self.scale = np.where(std > 1e-6, std, 1.)
        return self

    def transform(self, features):
        if self.mean is None:
            raise RuntimeError("Fit scaler on train first")
        values = np.asarray(features, dtype=np.float64)[:, NUMERIC_COLUMNS]
        if np.isinf(values).any():
            raise ValueError("Infinite numeric features")
        standardized = (np.where(np.isfinite(values), values, self.mean)-self.mean)/self.scale
        return np.ascontiguousarray(standardized, dtype=np.float32)

    def state(self):
        if self.mean is None:
            raise RuntimeError("Unfitted scaler")
        return {"numeric_feature_names": list(NUMERIC_NAMES), "count": self.count.tolist(),
                "mean": self.mean.tolist(), "scale": self.scale.tolist(), "ddof": 0,
                "missing_policy": "training mean, then z=0", "fit_source": "train direct samples only"}

    @classmethod
    def from_state(cls, state):
        if state["numeric_feature_names"] != list(NUMERIC_NAMES):
            raise ValueError("Numeric feature order changed")
        scaler = cls()
        scaler.count = np.asarray(state["count"], dtype=np.int64)
        scaler.mean = np.asarray(state["mean"], dtype=np.float64)
        scaler.scale = np.asarray(state["scale"], dtype=np.float64)
        if not np.isfinite(scaler.mean).all() or not np.isfinite(scaler.scale).all() or (scaler.scale <= 0).any():
            raise ValueError("Invalid scaler checkpoint")
        return scaler


def embedding_ids(features):
    values = np.asarray(features)[:, ID_COLUMNS]
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Embedding IDs must be finite integers")
    ids = values.astype(np.int16)
    ids[:, 2] -= 1  # existing features use h=1..16; embedding uses 0..15
    if (ids < 0).any() or (ids[:, 2] >= 16).any():
        raise ValueError("Invalid categorical/horizon IDs")
    return np.ascontiguousarray(ids)


class DirectMLPDataset(Dataset):
    """Prepared numeric features and IDs; vectorized access supports whole batches."""

    def __init__(self, numeric, identities, labels):
        if len(numeric) != len(identities) or len(numeric) != len(labels):
            raise ValueError("MLP row counts differ")
        self.numeric, self.identities, self.labels = numeric, identities, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {"numeric": torch.from_numpy(np.array(self.numeric[index], dtype=np.float32, copy=True)),
                "identities": torch.from_numpy(np.array(self.identities[index], dtype=np.int64, copy=True)),
                "labels": torch.from_numpy(np.array(self.labels[index], dtype=np.float32, copy=True))}


class DirectMLP(nn.Module):
    def __init__(self, n_stores, n_families, n_numeric=len(NUMERIC_NAMES),
                 embedding_size=8, hidden_sizes=(256, 128, 64), dropout=.2, horizon=16):
        super().__init__()
        if n_numeric != len(NUMERIC_NAMES) or tuple(hidden_sizes) != (256, 128, 64) or horizon != 16:
            raise ValueError("Expected frozen 32-number / 256-128-64 / 16-horizon MLP")
        self.store_embedding = nn.Embedding(n_stores, embedding_size)
        self.family_embedding = nn.Embedding(n_families, embedding_size)
        self.horizon_embedding = nn.Embedding(horizon, embedding_size)
        layers, width = [], n_numeric+3*embedding_size
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)])
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, numeric, identities):
        values = torch.cat((numeric, self.store_embedding(identities[:, 0]),
                            self.family_embedding(identities[:, 1]),
                            self.horizon_embedding(identities[:, 2])), dim=-1)
        return self.network(values).squeeze(-1)


def predict_mlp_batch(model, batch):
    # Explicit allowlist: target labels are never inputs to the network.
    return model(batch["numeric"], batch["identities"])

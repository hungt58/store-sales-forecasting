"""Direct 90 -> 16 encoder-decoder GRU; no targets enter forward()."""

from __future__ import annotations

import torch
from torch import nn

from src.dataset import FUTURE_FEATURE_NAMES


class EncoderDecoderGRU(nn.Module):
    """Return normalized log-sales [batch, horizon, 1].

    The encoder reads normalized history, its mask, and static embeddings.
    Its final hidden state initializes the decoder. The decoder reads only
    known future covariates, covariate masks and the same static embeddings.
    Dropout is explicit, including when num_layers=1. Missing inputs are
    zeroed before they reach the network. Decoder does not use teacher forcing.
    """

    def __init__(self, n_stores, n_families, n_future_features=len(FUTURE_FEATURE_NAMES),
                 hidden_size=48, embedding_size=8, num_layers=1, dropout=0.15):
        super().__init__()
        if min(n_stores, n_families, hidden_size, embedding_size, num_layers) <= 0:
            raise ValueError("Kích thước mô hình phải dương")
        if n_future_features != len(FUTURE_FEATURE_NAMES) or not 0 <= dropout < 1:
            raise ValueError("Số biến tương lai hoặc dropout không hợp lệ")
        self.store_embedding = nn.Embedding(n_stores, embedding_size)
        self.family_embedding = nn.Embedding(n_families, embedding_size)
        identity_size = 2 * embedding_size
        self.input_dropout = nn.Dropout(dropout)
        self.encoder = nn.GRU(2 + identity_size, hidden_size, num_layers=num_layers,
                              batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.decoder = nn.GRU(2 * n_future_features + identity_size, hidden_size,
                              num_layers=num_layers, batch_first=True,
                              dropout=dropout if num_layers > 1 else 0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))
        # Fixed calendar units; no statistics are fitted on future covariates.
        units = torch.ones(n_future_features)
        units[FUTURE_FEATURE_NAMES.index("day_of_week")] = 6
        units[FUTURE_FEATURE_NAMES.index("day_of_month")] = 31
        self.register_buffer("future_units", units)

    def forward(self, past_sales, past_mask, future_known, future_known_mask,
                store_id, family_id):
        identity = torch.cat((self.store_embedding(store_id),
                              self.family_embedding(family_id)), dim=-1)
        encoder_input = torch.cat((
            torch.where(past_mask.bool(), past_sales, 0), past_mask.to(past_sales.dtype),
            identity[:, None, :].expand(-1, past_sales.size(1), -1),
        ), dim=-1)
        _, context = self.encoder(self.input_dropout(encoder_input))
        future = torch.where(future_known_mask.bool(), future_known, 0) / self.future_units
        decoder_input = torch.cat((
            future, future_known_mask.to(future.dtype),
            identity[:, None, :].expand(-1, future_known.size(1), -1),
        ), dim=-1)
        states, _ = self.decoder(self.input_dropout(decoder_input), context)
        return self.head(states)


def predict_batch(model, batch):
    """Explicit input allowlist: labels/normalization statistics are not inputs."""
    return model(batch["past_sales"], batch["past_mask"],
                 batch["future_known"], batch["future_known_mask"],
                 batch["store_id"], batch["family_id"])

"""Global GRU with store/family embeddings and known target-day features."""

import torch
from torch import nn


class SalesGRU(nn.Module):
    def __init__(self, n_stores, n_families, n_features, hidden_size=64):
        super().__init__()
        self.store_embedding = nn.Embedding(n_stores, 8)
        self.family_embedding = nn.Embedding(n_families, 8)
        self.gru = nn.GRU(n_features + 16, hidden_size, batch_first=True)
        # Current-day covariates exclude sales and its availability flag.
        self.head = nn.Sequential(
            nn.Linear(hidden_size + n_features - 2 + 16, hidden_size),
            nn.ReLU(), nn.Linear(hidden_size, 1),
        )

    def forward(self, history, current_covariates, store, family):
        identity = torch.cat((self.store_embedding(store),
                              self.family_embedding(family)), dim=-1)
        repeated = identity.unsqueeze(1).expand(-1, history.size(1), -1)
        _, state = self.gru(torch.cat((history, repeated), dim=-1))
        return self.head(torch.cat((state[-1], current_covariates, identity), dim=-1)).squeeze(-1)

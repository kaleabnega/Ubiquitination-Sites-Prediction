"""Single-head, lysine-centred network with differentiable spaced-residue interactions.

The pair and unary modes have identical trainable parameter shapes.  The unary
mode replaces each multiplicative residue-pair feature with an additive one;
it is an ablation of the explicit interaction, not a second prediction branch.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SitePairNetwork(nn.Module):
    def __init__(
        self,
        aaindex_lookup: torch.Tensor,
        *,
        mode: str = "pair",
        hidden: int = 128,
        pair_dim: int = 64,
        dropout: float = 0.25,
        offsets: tuple[int, ...] = (1, 2, 3, 4, 5),
    ) -> None:
        super().__init__()
        if mode not in {"pair", "unary"}:
            raise ValueError("mode must be 'pair' or 'unary'")
        if aaindex_lookup.shape != (21, 31):
            raise ValueError("AAindex lookup must have shape (21, 31)")
        if not offsets or min(offsets) < 1 or max(offsets) >= 49:
            raise ValueError("Pair offsets must lie in [1, 48]")
        self.mode = mode
        self.offsets = offsets
        self.register_buffer("aaindex_lookup", aaindex_lookup.float().clone())
        self.embedding = nn.Embedding(21, 32, padding_idx=20)
        self.input_projection = nn.Sequential(nn.Linear(63, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.depthwise = nn.ModuleList(
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden)
            for kernel in (3, 5, 9)
        )
        self.pointwise = nn.Conv1d(hidden * 3, hidden, 1)
        self.residual_norm = nn.LayerNorm(hidden)
        self.center_query = nn.Linear(hidden, hidden)
        self.position_bias = nn.Parameter(torch.zeros(49))
        self.pair_left = nn.Linear(hidden, pair_dim)
        self.pair_right = nn.Linear(hidden, pair_dim)
        self.pair_score = nn.Linear(pair_dim, 1)
        self.pair_position_bias = nn.Parameter(torch.zeros(len(offsets), 49))
        self.pair_output = nn.Sequential(
            nn.Linear(len(offsets) * pair_dim, hidden), nn.LayerNorm(hidden), nn.GELU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[1] != 49:
            raise ValueError("Expected token tensor with shape [batch, 49]")
        if torch.any(tokens[:, 24] != 11):  # ALPHABET = ARNDCQEGHILKMFPSTWYV-
            raise ValueError("The central residue must be lysine")
        aaindex = F.embedding(tokens, self.aaindex_lookup)
        raw = self.input_projection(torch.cat((self.embedding(tokens), aaindex), dim=-1))
        channels = raw.transpose(1, 2)
        local = torch.cat(tuple(conv(channels) for conv in self.depthwise), dim=1)
        encoded = self.residual_norm(raw + F.gelu(self.pointwise(local).transpose(1, 2)))
        center = encoded[:, 24]
        attention = (
            (encoded * self.center_query(center).unsqueeze(1)).sum(-1)
            / (encoded.shape[-1] ** 0.5)
            + self.position_bias
        )
        attention = attention.masked_fill(tokens == 20, -1e4)
        pooled = (encoded * attention.softmax(dim=1).unsqueeze(-1)).sum(dim=1)

        left, right = self.pair_left(raw), self.pair_right(raw)
        pair_summaries = []
        for offset_index, distance in enumerate(self.offsets):
            if self.mode == "pair":
                features = left[:, :-distance] * right[:, distance:]
            else:
                features = left[:, :-distance] + right[:, distance:]
            scores = self.pair_score(torch.tanh(features)).squeeze(-1)
            scores = scores + self.pair_position_bias[offset_index, :-distance]
            valid = (tokens[:, :-distance] != 20) & (tokens[:, distance:] != 20)
            scores = scores.masked_fill(~valid, -1e4)
            pair_summaries.append(
                (features * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
            )
        pair_summary = self.pair_output(torch.cat(pair_summaries, dim=-1))
        return self.classifier(torch.cat((center, pooled, pair_summary), dim=-1)).squeeze(-1)

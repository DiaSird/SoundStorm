"""Input embedding of SoundStorm (paper Section 3.1).

Each frame t carries one conditioning (semantic) token and Q acoustic tokens,
one per RVQ level. Every token is embedded with its own table and all the
embeddings of the same frame are summed. The Conformer therefore sees a
sequence of length T (number of frames), independent of Q.
"""

from __future__ import annotations

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    """Sum of the semantic embedding and Q per-level acoustic embeddings."""

    def __init__(
        self, num_levels: int, codebook_size: int, semantic_vocab_size: int, dim: int
    ) -> None:
        super().__init__()
        self.num_levels = num_levels
        # Index `codebook_size` is reserved for the special MASK token.
        self.mask_id = codebook_size
        self.semantic = nn.Embedding(semantic_vocab_size, dim)
        self.acoustic = nn.ModuleList(
            nn.Embedding(codebook_size + 1, dim) for _ in range(num_levels)
        )

    def forward(self, semantic: torch.Tensor, acoustic: torch.Tensor) -> torch.Tensor:
        """
        Args:
            semantic: Conditioning tokens (B, T). Never masked.
            acoustic: Acoustic tokens (B, T, Q). May contain `mask_id`.

        Returns:
            Frame embeddings (B, T, dim).
        """
        x = self.semantic(semantic)
        for level, table in enumerate(self.acoustic):
            x = x + table(acoustic[..., level])
        return x

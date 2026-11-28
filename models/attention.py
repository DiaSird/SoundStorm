"""Multi-head self-attention written out by hand (no nn.MultiheadAttention)."""

from __future__ import annotations

import math

import torch
from torch import nn

from models.rotary import RotaryEmbedding


class MultiHeadSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with rotary position embeddings.

    SoundStorm attends in both directions (no causal mask) because every
    frame may depend on past and future frames when filling in masked tokens.
    """

    def __init__(
        self, dim: int, num_heads: int, dropout: float = 0.0, rope_base: float = 10000.0
    ) -> None:
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})"
            )

        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # A single projection produces queries, keys and values at once.
        self.qkv_proj = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.rotary = RotaryEmbedding(self.head_dim, base=rope_base)
        self.attn_dropout = nn.Dropout(dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, dim) -> (B, heads, T, head_dim)."""
        batch, time, _ = x.shape
        return x.view(batch, time, self.num_heads, self.head_dim).transpose(1, 2)

    @staticmethod
    def merge_heads(x: torch.Tensor) -> torch.Tensor:
        """(B, heads, T, head_dim) -> (B, T, dim)."""
        batch, heads, time, head_dim = x.shape
        return x.transpose(1, 2).reshape(batch, time, heads * head_dim)

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input features (B, T, dim).
            padding_mask: Bool (B, T), True for real frames, False for padding.
                Padded frames are removed from the keys so no real frame
                attends to them.

        Returns:
            Output features (B, T, dim).
        """
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q, k, v = self.split_heads(q), self.split_heads(k), self.split_heads(v)

        # Inject relative position information into queries and keys only.
        q = self.rotary(q)
        k = self.rotary(k)

        # Scaled dot-product scores: (B, H, T_query, T_key).
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if padding_mask is not None:
            # Broadcast (B, T_key) to (B, 1, 1, T_key). We use the dtype's most
            # negative finite value instead of -inf so that bf16/fp16 never
            # produce NaN, even for a row whose keys are all padding.
            key_mask = padding_mask[:, None, None, :]
            scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)

        # Softmax in float32 for numerical stability, then back to v's dtype.
        weights = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        weights = self.attn_dropout(weights)

        out = torch.matmul(weights, v)  # (B, H, T, head_dim)

        return self.out_proj(self.merge_heads(out))

"""Rotary positional embeddings (RoPE), Su et al. 2021.

RoPE encodes position by rotating pairs of feature dimensions of the query
and key vectors by an angle proportional to the position. For a query at
position m and a key at position n, the rotation makes their dot product
depend only on the offset (m - n), so attention becomes relative-position
aware without adding any learned parameters.
"""

from __future__ import annotations

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate feature pairs by 90 degrees: (x1, x2) -> (-x2, x1).

    The last dimension is split into two halves; element i of the first half
    and element i of the second half form one 2D pair.
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class RotaryEmbedding(nn.Module):
    """Applies RoPE to tensors of shape (batch, heads, time, head_dim)."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

        # One rotation frequency per feature pair. Low pairs rotate fast,
        # high pairs rotate slowly: inv_freq_i = base^(-2i / head_dim).
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))

        # Not a parameter and not saved in checkpoints (recomputed from args).
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin tables of shape (seq_len, head_dim)."""
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(positions, self.inv_freq)  # (T, head_dim / 2)

        # Duplicate so that both halves of a pair share the same angle,
        # matching the layout used by rotate_half().
        angles = torch.cat([angles, angles], dim=-1)  # (T, head_dim)

        return angles.cos().to(dtype), angles.sin().to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate `x` (B, H, T, D) according to each time step's position."""
        cos, sin = self.cos_sin(x.shape[-2], x.device, x.dtype)

        # 2D rotation of each pair: [x1, x2] -> [x1*cos - x2*sin, x2*cos + x1*sin]
        return x * cos + rotate_half(x) * sin

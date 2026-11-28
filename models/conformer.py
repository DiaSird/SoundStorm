"""Conformer encoder (Gulati et al. 2020) implemented from basic layers.

One Conformer block follows the "Macaron" layout:

    x = x + 1/2 * FeedForward(x)
    x = x + SelfAttention(x)
    x = x + Convolution(x)
    x = x + 1/2 * FeedForward(x)
    x = LayerNorm(x)

Self-attention models global context; the convolution module models local
patterns, which suits audio token sequences well.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from models.attention import MultiHeadSelfAttention

ConvNorm = Literal["batch_norm", "layer_norm"]


class FeedForwardModule(nn.Module):
    """LayerNorm -> Linear -> Swish -> Dropout -> Linear -> Dropout."""

    def __init__(self, dim: int, ff_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ff_dim),
            nn.SiLU(),  # Swish activation
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel axis of a (B, C, T) tensor."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def build_conv_norm(kind: ConvNorm, channels: int) -> nn.Module:
    """Normalization used after the depthwise convolution.

    - "batch_norm": the original Conformer / paper setting. Its batch
      statistics also see the zero-filled padded frames.
    - "layer_norm": proposed alternative. Normalizes every frame on its own,
      so padding never changes the result for real frames.
    """
    if kind == "batch_norm":
        return nn.BatchNorm1d(channels)
    if kind == "layer_norm":
        return ChannelLayerNorm(channels)

    raise ValueError(f"Unknown conv_norm: {kind!r}")


class ConvolutionModule(nn.Module):
    """LayerNorm -> Pointwise conv -> GLU -> Depthwise conv -> Norm -> Swish
    -> Pointwise conv -> Dropout."""

    def __init__(
        self,
        dim: int,
        kernel_size: int,
        dropout: float = 0.0,
        conv_norm: ConvNorm = "batch_norm",
    ) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(
                f"kernel_size must be odd to keep the length, got {kernel_size}"
            )
        self.layer_norm = nn.LayerNorm(dim)

        # Expand to 2*dim so that GLU (gated linear unit) can split it into
        # values and gates and return dim channels.
        self.pointwise_in = nn.Conv1d(dim, 2 * dim, kernel_size=1)
        self.glu = nn.GLU(dim=1)

        # groups=dim: each channel gets its own temporal filter (depthwise).
        self.depthwise = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )

        self.norm = build_conv_norm(conv_norm, dim)
        self.activation = nn.SiLU()
        self.pointwise_out = nn.Conv1d(dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """x: (B, T, dim), padding_mask: bool (B, T). Returns (B, T, dim)."""
        x = self.layer_norm(x).transpose(1, 2)  # Conv1d expects (B, C, T)
        x = self.glu(self.pointwise_in(x))
        if padding_mask is not None:
            # Zero the padded frames so the depthwise kernel, which looks at
            # neighbours, cannot leak padding values into real frames.
            x = x.masked_fill(~padding_mask[:, None, :], 0.0)
        x = self.depthwise(x)
        x = self.activation(self.norm(x))
        x = self.dropout(self.pointwise_out(x))

        return x.transpose(1, 2)


class SelfAttentionModule(nn.Module):
    """LayerNorm -> Multi-head self-attention (with RoPE) -> Dropout."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attention = MultiHeadSelfAttention(dim, num_heads, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.dropout(self.attention(self.norm(x), padding_mask))


class ConformerBlock(nn.Module):
    """One Macaron-style Conformer block (see module docstring)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ff_dim: int,
        kernel_size: int,
        dropout: float = 0.0,
        conv_norm: ConvNorm = "batch_norm",
    ) -> None:
        super().__init__()
        self.ff1 = FeedForwardModule(dim, ff_dim, dropout)
        self.attention = SelfAttentionModule(dim, num_heads, dropout)
        self.conv = ConvolutionModule(dim, kernel_size, dropout, conv_norm)
        self.ff2 = FeedForwardModule(dim, ff_dim, dropout)
        self.final_norm = nn.LayerNorm(dim)

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)  # half-step feed-forward (Macaron)
        x = x + self.attention(x, padding_mask)
        x = x + self.conv(x, padding_mask)
        x = x + 0.5 * self.ff2(x)
        return self.final_norm(x)


class Conformer(nn.Module):
    """A stack of `depth` Conformer blocks."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        ff_dim: int,
        kernel_size: int,
        dropout: float = 0.0,
        conv_norm: ConvNorm = "batch_norm",
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            ConformerBlock(dim, num_heads, ff_dim, kernel_size, dropout, conv_norm)
            for _ in range(depth)
        )

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, padding_mask)
        return x

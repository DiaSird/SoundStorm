"""SoundStorm network: embedding -> Conformer -> one output head per RVQ level."""

from __future__ import annotations

import torch
from torch import nn

from models.conformer import Conformer, ConvNorm
from models.decoding import (
    num_still_masked,
    sample_candidates,
    select_remask,
    steps_per_level,
)
from models.embedding import TokenEmbedding


class SoundStorm(nn.Module):
    """Bidirectional masked token model over RVQ acoustic tokens.

    Args:
        num_levels: Number of acoustic RVQ levels Q to model.
        codebook_size: Vocabulary size of each acoustic level (C).
        semantic_vocab_size: Vocabulary size of the conditioning tokens.
        dim: Model width.
        depth: Number of Conformer blocks.
        num_heads: Attention heads.
        ff_dim: Hidden width of the feed-forward modules.
        kernel_size: Depthwise convolution kernel size.
        dropout: Dropout probability.
        conv_norm: "batch_norm" (paper) or "layer_norm" (proposal).
    """

    def __init__(
        self,
        num_levels: int,
        codebook_size: int,
        semantic_vocab_size: int,
        dim: int,
        depth: int,
        num_heads: int,
        ff_dim: int,
        kernel_size: int,
        dropout: float = 0.0,
        conv_norm: ConvNorm = "batch_norm",
    ) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.embedding = TokenEmbedding(
            num_levels, codebook_size, semantic_vocab_size, dim
        )
        self.conformer = Conformer(
            dim, depth, num_heads, ff_dim, kernel_size, dropout, conv_norm
        )
        # Q dense heads, one per RVQ level (paper Section 3.1).
        self.heads = nn.ModuleList(
            nn.Linear(dim, codebook_size) for _ in range(num_levels)
        )

    @property
    def mask_id(self) -> int:
        return self.embedding.mask_id

    def forward(
        self,
        semantic: torch.Tensor,
        acoustic: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a (partially masked) token sequence.

        Args:
            semantic: (B, T) conditioning tokens.
            acoustic: (B, T, Q) acoustic tokens, masked positions = mask_id.
            padding_mask: Optional bool (B, T), True for real frames.

        Returns:
            Hidden states (B, T, dim). Apply `logits()` to get predictions.
        """
        x = self.embedding(semantic, acoustic)
        return self.conformer(x, padding_mask)

    def logits(self, hidden: torch.Tensor, level: int) -> torch.Tensor:
        """Project hidden states (..., dim) to logits (..., C) of one level."""
        return self.heads[level](hidden)

    @torch.no_grad()
    def generate(
        self,
        semantic: torch.Tensor,
        prompt_acoustic: torch.Tensor | None = None,
        num_steps: list[int] | None = None,
        temperature: float = 1.0,
        greedy_last_step: bool = True,
    ) -> torch.Tensor:
        """Iterative parallel decoding, coarse-to-fine over RVQ levels.

        Args:
            semantic: (B, T) conditioning tokens for the whole output
                (prompt frames first, if a prompt is given).
            prompt_acoustic: Optional (B, P, Q) acoustic tokens of the voice
                prompt. They are kept fixed; frames P..T-1 are generated.
            num_steps: Iterations per level. Default (16, 1, ..., 1).
            temperature: Sampling temperature for candidates.
            greedy_last_step: Use argmax at the last iteration of each level
                (paper). False samples there too.

        Returns:
            Acoustic tokens (B, T, Q) including the prompt frames.
        """
        batch_size, num_frames = semantic.shape
        device = semantic.device
        num_steps = num_steps or steps_per_level(self.num_levels)

        if len(num_steps) != self.num_levels:
            raise ValueError(
                f"num_steps needs {self.num_levels} entries, got {len(num_steps)}"
            )

        # Start with everything masked, then copy in the prompt.
        acoustic = torch.full(
            (batch_size, num_frames, self.num_levels),
            self.mask_id,
            dtype=torch.long,
            device=device,
        )

        prompt_len = 0
        if prompt_acoustic is not None:
            prompt_len = prompt_acoustic.shape[1]
            acoustic[:, :prompt_len] = prompt_acoustic

        for level in range(self.num_levels):
            acoustic[..., level] = self.decode_level(
                semantic,
                acoustic,
                level,
                prompt_len,
                num_steps[level],
                temperature,
                greedy_last_step,
            )

        return acoustic

    def decode_level(
        self,
        semantic: torch.Tensor,
        acoustic: torch.Tensor,
        level: int,
        prompt_len: int,
        num_steps: int,
        temperature: float,
        greedy_last_step: bool,
    ) -> torch.Tensor:
        """Fill in all masked tokens of one RVQ level. Returns (B, T)."""
        tokens = acoustic[..., level].clone()
        masked = torch.zeros_like(tokens, dtype=torch.bool)
        masked[:, prompt_len:] = True
        num_total = masked.sum(dim=1)

        for step in range(num_steps):
            # Model sees the current state of this level (fixed + MASK).
            current = acoustic.clone()
            current[..., level] = tokens
            logits = self.logits(self(semantic, current), level)  # (B, T, C)

            greedy = greedy_last_step and step == num_steps - 1
            candidates, confidence = sample_candidates(logits, temperature, greedy)

            num_to_mask = num_still_masked(
                num_total, masked.sum(dim=1), step, num_steps
            )
            still_masked = select_remask(confidence, masked, num_to_mask)

            # Commit candidates at positions that were masked and are now fixed.
            commit = masked & ~still_masked
            tokens = torch.where(commit, candidates, tokens)
            masked = still_masked

        return tokens

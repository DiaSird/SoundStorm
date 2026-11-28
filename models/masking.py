"""Training-time masking scheme of SoundStorm (paper Section 3.2).

For every example in the batch:
    1. Sample a prompt length t ~ U{0, T-1}. Frames before t are a voice
       prompt and are never masked.
    2. Sample the current RVQ level q ~ U{1, Q}.
    3. Sample a masking ratio p = cos(u), u ~ U[0, pi/2] (cosine schedule).
    4. At level q, mask each non-prompt frame independently with prob. p.
    5. At all finer levels (> q), mask every non-prompt frame.
    6. Coarser levels (< q) and the semantic tokens stay visible.
The loss is computed only on the masked tokens of level q.

All random numbers are drawn on the CPU from an optional torch.Generator so
validation can use a fixed seed and stay reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class MaskedBatch:
    """Result of applying the training mask.

    Attributes:
        inputs: Acoustic tokens (B, T, Q) with masked positions set to mask_id.
        loss_mask: Bool (B, T). True where level `levels[b]` was masked, i.e.
            where the cross-entropy loss is computed.
        levels: Long (B,). Current RVQ level q of each example (0-based).
    """

    inputs: torch.Tensor
    loss_mask: torch.Tensor
    levels: torch.Tensor


def _rand(shape: tuple[int, ...], generator: torch.Generator | None) -> torch.Tensor:
    """Uniform [0, 1) samples on the CPU."""
    return torch.rand(shape, generator=generator)


def sample_prompt_lengths(
    lengths: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """t ~ U{0, length-1} per example. Returns long (B,) on the CPU."""
    lengths = lengths.cpu()
    return (
        (_rand(tuple(lengths.shape), generator) * lengths).long().clamp(max=lengths - 1)
    )


def sample_levels(
    batch_size: int, num_levels: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """q ~ U{0, Q-1} (0-based) per example. Returns long (B,)."""
    return torch.randint(0, num_levels, (batch_size,), generator=generator)


def sample_mask_ratios(
    batch_size: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """p = cos(u), u ~ U[0, pi/2] per example. Returns float (B,)."""
    u = _rand((batch_size,), generator) * (math.pi / 2)
    return torch.cos(u)


def force_one_masked_token(
    level_mask: torch.Tensor,
    eligible: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mask one random eligible frame in rows where nothing was masked.

    Proposed safeguard (not in the paper): with p close to 0 or a short
    sequence, Bernoulli sampling can mask nothing, and that example then gives
    no training signal.
    """
    empty_rows = ~level_mask.any(dim=1) & eligible.any(dim=1)
    if not empty_rows.any():
        return level_mask

    # Random score for eligible frames, -1 elsewhere; argmax picks one
    # eligible frame uniformly at random.
    scores = torch.where(
        eligible, _rand(tuple(eligible.shape), generator), torch.tensor(-1.0)
    )
    chosen = torch.zeros_like(level_mask)
    chosen[torch.arange(len(scores)), scores.argmax(dim=1)] = True

    return level_mask | (chosen & empty_rows[:, None])


def sample_training_mask(
    acoustic: torch.Tensor,
    padding_mask: torch.Tensor,
    mask_id: int,
    ensure_masked_token: bool = False,
    generator: torch.Generator | None = None,
) -> MaskedBatch:
    """Apply the SoundStorm masking scheme.

    Args:
        acoustic: Ground-truth acoustic tokens (B, T, Q).
        padding_mask: Bool (B, T), True for real frames.
        mask_id: Token id that stands for MASK.
        ensure_masked_token: If True, guarantee at least one masked token at
            level q per example (proposal). False follows the paper.
        generator: Optional CPU generator for reproducible masks.
    """
    device = acoustic.device
    batch_size, num_frames, num_levels = acoustic.shape
    lengths = padding_mask.sum(dim=1).clamp(min=1)

    # Steps 1-3: per-example random draws (CPU), then moved to the device.
    prompt_lengths = sample_prompt_lengths(lengths, generator)
    levels = sample_levels(batch_size, num_levels, generator)
    ratios = sample_mask_ratios(batch_size, generator)

    # Frames that may be masked: after the prompt and not padding.
    frame_index = torch.arange(num_frames)[None, :]  # (1, T)
    eligible = (frame_index >= prompt_lengths[:, None]) & padding_mask.cpu()

    # Step 4: Bernoulli(p) mask at the current level q.
    level_mask = (
        _rand((batch_size, num_frames), generator) < ratios[:, None]
    ) & eligible
    if ensure_masked_token:
        level_mask = force_one_masked_token(level_mask, eligible, generator)

    # Combine into a (B, T, Q) mask over all levels.
    level_index = torch.arange(num_levels)[None, None, :]  # (1, 1, Q)
    q = levels[:, None, None]  # (B, 1, 1)
    mask_current = level_mask[:, :, None] & (level_index == q)
    mask_finer = eligible[:, :, None] & (level_index > q)  # step 5
    full_mask = (mask_current | mask_finer).to(device)

    inputs = acoustic.masked_fill(full_mask, mask_id)

    return MaskedBatch(
        inputs=inputs, loss_mask=level_mask.to(device), levels=levels.to(device)
    )

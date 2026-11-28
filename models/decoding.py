"""Helpers for iterative parallel decoding (paper Section 3.3, MaskGIT-style).

Within one RVQ level, decoding runs S iterations. Each iteration:
    1. predicts all masked tokens of the level in parallel,
    2. samples a candidate token for every masked position,
    3. keeps the most confident candidates and re-masks the rest.
The number of positions that stay masked follows a cosine schedule, so few
tokens are fixed early and many late. The paper uses greedy (argmax)
decoding for the last iteration of each level.
"""

from __future__ import annotations

import math

import torch


def steps_per_level(
    num_levels: int, first_level_steps: int = 16, other_level_steps: int = 1
) -> list[int]:
    """Paper default: (16, 1, 1, ..., 1) iterations for the RVQ levels."""
    return [first_level_steps] + [other_level_steps] * (num_levels - 1)


def num_still_masked(
    num_total: torch.Tensor, num_current: torch.Tensor, step: int, num_steps: int
) -> torch.Tensor:
    """How many positions remain masked after iteration `step` (0-based).

    Cosine schedule: floor(N * cos(pi/2 * (step + 1) / S)). It reaches 0 at the
    last iteration. We also make sure every iteration fixes at least one token.

    Args:
        num_total: (B,) masked positions at the start of the level (N).
        num_current: (B,) masked positions before this iteration.
    """
    ratio = math.cos(math.pi / 2 * (step + 1) / num_steps)
    target = torch.floor(num_total.float() * ratio).long()
    return torch.minimum(target, (num_current - 1).clamp(min=0))


def sample_candidates(
    logits: torch.Tensor, temperature: float = 1.0, greedy: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick a token per position and return its probability as confidence.

    Args:
        logits: (B, T, C) scores for one RVQ level.
        temperature: Softmax temperature for sampling (ignored if greedy).
        greedy: If True, take the argmax token.

    Returns:
        tokens: Long (B, T).
        confidence: Float (B, T), model probability of the chosen token.
    """
    probs = torch.softmax(logits.float(), dim=-1)
    if greedy or temperature <= 0:
        tokens = probs.argmax(dim=-1)
    else:
        sample_probs = torch.softmax(logits.float() / temperature, dim=-1)
        flat = sample_probs.reshape(-1, sample_probs.shape[-1])
        tokens = torch.multinomial(flat, num_samples=1).view(probs.shape[:-1])

    confidence = probs.gather(-1, tokens[..., None]).squeeze(-1)
    return tokens, confidence


def select_remask(
    confidence: torch.Tensor, masked: torch.Tensor, num_to_mask: torch.Tensor
) -> torch.Tensor:
    """Choose which masked positions stay masked: the least confident ones.

    Args:
        confidence: (B, T) confidence of each candidate.
        masked: Bool (B, T), currently masked positions.
        num_to_mask: Long (B,), how many positions should stay masked.

    Returns:
        Bool (B, T) mask for the next iteration.
    """
    # Already-fixed positions get +inf so they are never picked.
    confidence = confidence.masked_fill(~masked, float("inf"))

    # rank[b, t] = position of t when row b is sorted by ascending confidence.
    rank = confidence.argsort(dim=-1).argsort(dim=-1)

    return rank < num_to_mask[:, None]

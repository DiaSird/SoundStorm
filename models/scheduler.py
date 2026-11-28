"""Learning-rate schedule: linear warmup followed by cosine decay."""

from __future__ import annotations

import math


def warmup_cosine(
    step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0
) -> float:
    """LR multiplier for `torch.optim.lr_scheduler.LambdaLR`.

    - steps [0, warmup): ramps linearly from ~0 to 1.
    - steps [warmup, total]: follows half a cosine from 1 down to min_lr_ratio.
    """
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)

    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

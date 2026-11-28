"""Batch variable-length waveforms by right-padding with zeros."""

from __future__ import annotations

import torch


def collate_waveforms(waveforms: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Args:
        waveforms: List of 1D tensors (S_i,).

    Returns:
        {"wav": (B, S_max) float32, "lengths": (B,) long}. The model turns
        `lengths` into a frame-level padding mask after tokenization.
    """
    lengths = torch.tensor([w.shape[0] for w in waveforms], dtype=torch.long)
    batch = torch.zeros(len(waveforms), int(lengths.max()), dtype=torch.float32)
    for i, waveform in enumerate(waveforms):
        batch[i, : waveform.shape[0]] = waveform
    return {"wav": batch, "lengths": lengths}

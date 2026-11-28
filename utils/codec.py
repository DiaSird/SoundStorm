"""Wrapper around the Mimi neural audio codec (kyutai/mimi).

This is the only file that imports `transformers`. Mimi produces 12.5
frames per second at 24 kHz. Codebook 0 is a "semantic" quantizer distilled
from WavLM; codebooks 1.. form an acoustic residual vector quantizer (RVQ).
SoundStorm uses codebook 0 as the conditioning signal and generates the
acoustic codebooks.

The codec is a plain Python object (not an nn.Module) on purpose: when it is
stored on a LightningModule it is not registered as a submodule, so its
weights are not trained, not put in train mode, and not saved in
checkpoints.
"""

from __future__ import annotations

import math

import torch


class MimiCodec:
    """Frozen Mimi encoder/decoder."""

    def __init__(
        self, model_name: str = "kyutai/mimi", device: str | torch.device = "cpu"
    ) -> None:
        from transformers import (
            MimiModel,
        )  # local import keeps the dependency contained

        self.model = MimiModel.from_pretrained(model_name)
        self.model.eval().requires_grad_(False)
        self.model.to(device)
        config = self.model.config
        self.sample_rate: int = config.sampling_rate  # 24000
        self.frame_rate: float = config.frame_rate  # 12.5
        self.frame_size: int = round(self.sample_rate / self.frame_rate)  # 1920 samples
        self.codebook_size: int = config.codebook_size  # 2048

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def to(self, device: str | torch.device) -> "MimiCodec":
        self.model.to(device)
        return self

    def num_frames(self, num_samples: torch.Tensor | int) -> torch.Tensor | int:
        """Number of codec frames for a waveform of `num_samples` samples."""
        if isinstance(num_samples, torch.Tensor):
            return torch.div(
                num_samples + self.frame_size - 1,
                self.frame_size,
                rounding_mode="floor",
            )
        return math.ceil(num_samples / self.frame_size)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor, num_quantizers: int) -> torch.Tensor:
        """Waveform (B, S) at 24 kHz -> codes (B, num_quantizers, T) long.

        Mimi uses causal convolutions, so zero padding on the right does not
        change the codes of earlier frames; batches can be right-padded.
        """
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            out = self.model.encode(
                waveform.float()[:, None, :], num_quantizers=num_quantizers
            )
        return out.audio_codes.long()

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Codes (B, K, T) -> waveform (B, S). K may be less than 32."""
        with torch.autocast(device_type=codes.device.type, enabled=False):
            out = self.model.decode(codes)
        return out.audio_values[:, 0]

"""Reusable inference engine shared by generate.py and the web UI.

Pipeline:
    content audio --Mimi--> semantic tokens (codebook 0)
    [optional voice prompt] --Mimi--> prompt semantic + acoustic tokens
    SoundStorm fills in the acoustic tokens (paper Section 3.3)
    [semantic ; generated acoustic] --Mimi decode--> waveform
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from models import SoundStormModule
from models.decoding import steps_per_level
from utils.codec import MimiCodec
from utils.resample import resample


@dataclass
class GenerationParams:
    """User-facing decoding settings (defaults follow the paper)."""

    first_level_steps: int = 16  # MaskGIT iterations for RVQ level 1
    other_level_steps: int = 1  # iterations for every finer level
    temperature: float = 1.0
    greedy_last_step: bool = True
    seed: int | None = 0
    # Only used when no separate prompt is given: the first N seconds of the
    # content itself become the prompt (continuation mode). 0 disables it.
    prompt_seconds: float = 0.0


@dataclass
class GenerationResult:
    generated: torch.Tensor  # (S,) waveform produced by SoundStorm
    resynthesis: torch.Tensor  # (S,) Mimi decode of the true tokens (quality ceiling)
    content: torch.Tensor  # (S,) content audio at the codec rate
    stats: dict = field(default_factory=dict)


class SoundStormEngine:
    """Loads a checkpoint plus Mimi once and generates on demand."""

    def __init__(self, ckpt_path: str, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_path = ckpt_path
        self.module = SoundStormModule.load_from_checkpoint(
            ckpt_path, map_location=self.device
        ).eval()
        self.num_levels: int = self.module.hparams.num_levels
        self.codec = MimiCodec(self.module.hparams.codec_name, device=self.device)
        self.sample_rate = self.codec.sample_rate

    def describe(self) -> dict:
        """Small summary of the loaded model for display."""
        h = self.module.hparams
        num_params = sum(p.numel() for p in self.module.model.parameters())
        return {
            "ckpt": self.ckpt_path,
            "device": self.device,
            "params_m": round(num_params / 1e6, 1),
            "num_levels": h.num_levels,
            "dim": h.dim,
            "depth": h.depth,
            "num_heads": h.num_heads,
            "conv_norm": h.conv_norm,
            "sample_rate": self.sample_rate,
            "frame_rate": self.codec.frame_rate,
        }

    def prepare(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Any mono waveform (S,) -> codec rate on the engine device."""
        return resample(waveform.float(), sample_rate, self.sample_rate).to(self.device)

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Codec-rate waveform (S,) -> Mimi codes (1, 1 + Q, T)."""
        return self.codec.encode(waveform[None], num_quantizers=1 + self.num_levels)

    def _sync(self) -> None:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

    @torch.no_grad()
    def generate(
        self,
        content: torch.Tensor,
        prompt: torch.Tensor | None = None,
        params: GenerationParams | None = None,
    ) -> GenerationResult:
        """
        Args:
            content: Codec-rate waveform (S,) providing what is said.
            prompt: Optional codec-rate waveform (S_p,) of the target voice.
            params: Decoding settings.
        """
        params = params or GenerationParams()
        if params.seed is not None:
            torch.manual_seed(params.seed)
        start = time.perf_counter()

        target = self.encode(content)  # (1, K, T)
        semantic, acoustic_true = target[:, 0], target[:, 1:].transpose(1, 2)
        num_frames = semantic.shape[1]

        # Three prompting modes.
        prompt_acoustic, drop = None, 0
        mode = "none"
        if prompt is not None:
            # Voice prompt from another recording: prepend its tokens.
            p = self.encode(prompt)
            semantic = torch.cat([p[:, 0], semantic], dim=1)
            prompt_acoustic = p[:, 1:].transpose(1, 2)
            drop = prompt_acoustic.shape[1]
            mode = "file"
        elif params.prompt_seconds > 0:
            # Continuation: keep the true tokens of the first N seconds.
            n = min(int(params.prompt_seconds * self.codec.frame_rate), num_frames - 1)
            if n > 0:
                prompt_acoustic = acoustic_true[:, :n]
                mode = "head"

        acoustic = self.module.model.generate(
            semantic,
            prompt_acoustic,
            num_steps=steps_per_level(
                self.num_levels, params.first_level_steps, params.other_level_steps
            ),
            temperature=params.temperature,
            greedy_last_step=params.greedy_last_step,
        )[:, drop:]

        codes = torch.cat([target[:, :1], acoustic.transpose(1, 2)], dim=1)
        generated = self.codec.decode(codes)[0]
        resynthesis = self.codec.decode(target)[0]
        self._sync()
        elapsed = time.perf_counter() - start

        duration = content.shape[-1] / self.sample_rate
        # Fraction of acoustic tokens identical to the true tokens (rough
        # sanity metric; sampling legitimately differs from the original).
        match = (acoustic == acoustic_true).float().mean().item()
        return GenerationResult(
            generated=generated.cpu(),
            resynthesis=resynthesis.cpu(),
            content=content.cpu(),
            stats={
                "duration_s": round(duration, 2),
                "elapsed_s": round(elapsed, 2),
                "rtf": round(elapsed / max(duration, 1e-6), 3),
                "frames": num_frames,
                "prompt_mode": mode,
                "prompt_frames": (
                    0 if prompt_acoustic is None else prompt_acoustic.shape[1]
                ),
                "forward_passes": params.first_level_steps
                + params.other_level_steps * (self.num_levels - 1),
                "token_match": round(match, 3),
            },
        )

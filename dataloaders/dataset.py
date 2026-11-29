"""Dataset that returns random crops of audio files as 24 kHz mono waveforms.

Tokenization does not happen here; the LightningModule tokenizes each batch
on the GPU. Because a new random window is drawn every time an item is
requested, every epoch sees different crops (paper Section 4.1: "sampling
random windows of length between 0 and 30 seconds from each example").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from dataloaders.index import scan_audio
from utils.audio import load_audio_segment, to_mono
from utils.resample import resample


class AudioCropDataset(Dataset):
    """Random (train) or fixed (validation) windows from audio files.

    Args:
        root: Directory (or list of directories) searched recursively for
            .wav/.flac/.ogg files. A list lets a config pick e.g. only the
            LibriTTS-R train subsets out of one download folder.
        use_cache: Keep a header index in `<root>/.soundstorm_index.tsv` so
            later runs only re-read new or changed files.
        sample_rate: Output sample rate (must match the codec, 24000 for Mimi).
        min_duration: Shortest crop in seconds. Files shorter than this are
            skipped. 0 follows the paper (U[0, 30s]); it is floored to
            `frame_duration` so that a crop always holds one codec frame.
        max_duration: Longest crop in seconds (paper: 30).
        random_crop: True draws a random length and offset (training).
            False takes the first `max_duration` seconds (validation).
        frame_duration: Duration of one codec frame (Mimi: 1/12.5 = 0.08 s).
    """

    def __init__(
        self,
        root: str | Path | list[str | Path],
        sample_rate: int = 24000,
        min_duration: float = 0.0,
        max_duration: float = 30.0,
        random_crop: bool = True,
        frame_duration: float = 0.08,
        use_cache: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.min_duration = max(min_duration, frame_duration)
        self.max_duration = max_duration
        self.random_crop = random_crop

        # numpy columns keep the dataset cheap to pickle for the worker
        # processes (Windows starts them with "spawn").
        roots = [root] if isinstance(root, (str, Path)) else list(root)
        self.paths: list[str] = []
        frames, rates = [], []
        for r in roots:
            p, f, sr = scan_audio(r, use_cache=use_cache)
            self.paths += p
            frames.append(f)
            rates.append(sr)
        frames = np.concatenate(frames) if frames else np.zeros(0, np.int64)
        rates = np.concatenate(rates) if rates else np.zeros(0, np.int32)

        keep = frames >= self.min_duration * rates
        keep &= rates > 0
        self.paths = [p for p, k in zip(self.paths, keep) if k]
        self.num_samples = frames[keep]
        self.file_rates = rates[keep]

        if not self.paths:
            raise FileNotFoundError(
                f"No audio files of at least {self.min_duration}s under {root}"
            )

    def __len__(self) -> int:
        return len(self.paths)

    def crop_window(
        self, index: int, generator: torch.Generator | None = None
    ) -> tuple[int, int]:
        """Return (start, length) of the window in the file's own samples."""
        total = int(self.num_samples[index])
        file_rate = int(self.file_rates[index])
        max_len = min(total, int(self.max_duration * file_rate))

        if not self.random_crop:
            return 0, max_len
        min_len = min(max_len, int(self.min_duration * file_rate))

        # torch RNG: DataLoader gives every worker its own seed automatically;
        # the length-bucketing sampler passes its own generator.
        length = int(torch.randint(min_len, max_len + 1, (1,), generator=generator))
        start = int(torch.randint(0, total - length + 1, (1,), generator=generator))

        return start, length

    def crop_seconds(self, index: int, length: int) -> float:
        return length / int(self.file_rates[index])

    def __getitem__(self, item: int | tuple[int, int, int]) -> torch.Tensor:
        """Returns a mono float32 waveform (S,) at `self.sample_rate`.

        `item` is an index (a window is drawn here) or (index, start, length)
        with a window chosen by `LengthBucketSampler`.
        """
        if isinstance(item, tuple):
            index, start, length = item
        else:
            index = item
            start, length = self.crop_window(index)
        waveform, file_rate = load_audio_segment(self.paths[index], start, length)

        return resample(to_mono(waveform), file_rate, self.sample_rate)

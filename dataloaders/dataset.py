"""Dataset that returns random crops of audio files as 24 kHz mono waveforms.

Tokenization does not happen here; the LightningModule tokenizes each batch
on the GPU. Because a new random window is drawn every time an item is
requested, every epoch sees different crops (paper Section 4.1: "sampling
random windows of length between 0 and 30 seconds from each example").
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from utils.audio import find_audio_files, get_audio_info, load_audio_segment, to_mono
from utils.resample import resample


class AudioCropDataset(Dataset):
    """Random (train) or fixed (validation) windows from audio files.

    Args:
        root: Directory searched recursively for .wav/.flac/.ogg files.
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
        root: str | Path,
        sample_rate: int = 24000,
        min_duration: float = 0.0,
        max_duration: float = 30.0,
        random_crop: bool = True,
        frame_duration: float = 0.08,
    ) -> None:
        self.sample_rate = sample_rate
        self.min_duration = max(min_duration, frame_duration)
        self.max_duration = max_duration
        self.random_crop = random_crop

        # Plain lists of str/int keep the dataset cheap to pickle for the
        # worker processes (Windows starts them with "spawn").
        self.paths: list[str] = []
        self.num_samples: list[int] = []
        self.file_rates: list[int] = []
        self._build_index(Path(root))

        if not self.paths:
            raise FileNotFoundError(
                f"No audio files of at least {self.min_duration}s under {root}"
            )

    def _build_index(self, root: Path) -> None:
        """Read only file headers to learn each file's length and sample rate."""
        for path in find_audio_files(root):
            num_samples, file_rate = get_audio_info(path)
            if num_samples / file_rate < self.min_duration:
                continue

            self.paths.append(str(path))
            self.num_samples.append(num_samples)
            self.file_rates.append(file_rate)

    def __len__(self) -> int:
        return len(self.paths)

    def crop_window(self, index: int) -> tuple[int, int]:
        """Return (start, length) of the window in the file's own samples."""
        total = self.num_samples[index]
        file_rate = self.file_rates[index]
        max_len = min(total, int(self.max_duration * file_rate))

        if not self.random_crop:
            return 0, max_len
        min_len = min(max_len, int(self.min_duration * file_rate))

        # torch RNG: DataLoader gives every worker its own seed automatically.
        length = int(torch.randint(min_len, max_len + 1, (1,)))
        start = int(torch.randint(0, total - length + 1, (1,)))

        return start, length

    def __getitem__(self, index: int) -> torch.Tensor:
        """Returns a mono float32 waveform (S,) at `self.sample_rate`."""
        start, length = self.crop_window(index)
        waveform, file_rate = load_audio_segment(self.paths[index], start, length)

        return resample(to_mono(waveform), file_rate, self.sample_rate)

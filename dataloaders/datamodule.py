"""LightningDataModule wiring the audio datasets into DataLoaders."""

from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from dataloaders.collate import collate_waveforms
from dataloaders.dataset import AudioCropDataset


class SoundStormDataModule(pl.LightningDataModule):
    """
    Args:
        train_dir: Directory of training audio (searched recursively).
        val_dir: Directory of validation audio (optional). None, a missing
            folder or a folder without audio disables validation.
        sample_rate: Waveform rate given to the codec (Mimi: 24000).
        min_duration: Shortest random crop in seconds (paper: 0, proposal: 1).
        max_duration: Longest crop in seconds (paper: 30).
        val_max_duration: Crop length for validation (first N seconds).
        batch_size: Examples per batch.
        num_workers: DataLoader worker processes (audio decode + resample).
    """

    def __init__(
        self,
        train_dir: str,
        val_dir: str | None = None,
        sample_rate: int = 24000,
        min_duration: float = 1.0,
        max_duration: float = 30.0,
        val_max_duration: float = 10.0,
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.sample_rate = sample_rate
        self.train_dataset: AudioCropDataset | None = None
        self.val_dataset: AudioCropDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        h = self.hparams
        if stage in ("fit", None) and self.train_dataset is None:
            self.train_dataset = AudioCropDataset(
                h.train_dir,
                h.sample_rate,
                h.min_duration,
                h.max_duration,
                random_crop=True,
            )
        if stage in ("fit", "validate", None) and self.val_dataset is None:
            self.val_dataset = self._optional_val_dataset()

    def _optional_val_dataset(self) -> AudioCropDataset | None:
        """Validation is optional: no val_dir, a missing folder or a folder
        without audio all mean "train without validation"."""
        h = self.hparams
        if not h.val_dir:
            return None
        if not Path(h.val_dir).is_dir():
            print(
                f"[data] val_dir {h.val_dir!r} not found: training without validation",
                flush=True,
            )
            return None
        try:
            return AudioCropDataset(
                h.val_dir, h.sample_rate, 0.0, h.val_max_duration, random_crop=False
            )
        except FileNotFoundError:
            print(
                f"[data] no audio in val_dir {h.val_dir!r}: training without validation",
                flush=True,
            )
            return None

    def _loader(self, dataset: AudioCropDataset, shuffle: bool) -> DataLoader:
        workers = self.hparams.num_workers
        return DataLoader(
            dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            drop_last=shuffle,
            num_workers=workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=workers > 0,  # avoid re-spawning workers each epoch
            collate_fn=collate_waveforms,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader | list:
        # An empty list tells Lightning there is no validation set.
        return self._loader(self.val_dataset, shuffle=False) if self.val_dataset else []

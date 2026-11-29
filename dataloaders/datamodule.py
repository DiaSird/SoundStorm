"""LightningDataModule wiring the audio datasets into DataLoaders."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from dataloaders.collate import collate_waveforms
from dataloaders.dataset import AudioCropDataset
from dataloaders.sampler import LengthBucketSampler
from dataloaders.tokens import (
    TokenCropDataset,
    collate_tokens,
    is_complete,
    is_token_dir,
    read_meta,
)


class SoundStormDataModule(pl.LightningDataModule):
    """
    Args:
        train_dir: Directory of training audio (searched recursively), or a
            list of directories (e.g. the LibriTTS-R train subsets).
        val_dir: Directory or list of directories of validation audio
            (optional). None, missing folders or folders without audio
            disable validation.
            Folders written by `python -m utils.pretokenize` are detected
            automatically: their Mimi codes are read directly and the
            training step skips the codec.
        use_cache: True: every audio folder is encoded with Mimi once (on
            the first run, before training) into a token folder under
            `cache_dir`, and later runs read the tokens. The training step
            then skips the codec. A cache is reused as long as it exists,
            even if the audio folder has been deleted; delete the cache
            folder to re-encode (files added later are not picked up).
            False: audio folders are encoded on the fly in every step.
            All folders of one split must then be audio folders, or all
            token folders.
        cache_dir: Where the token caches go: one sub-folder per audio
            folder, named after it. None: inside each audio folder
            (`<folder>/.soundstorm_tokens`).
        codec_name: Codec of the cache (linked to model.codec_name by train.py).
        num_codebooks: Codebooks stored in the cache (1 semantic + acoustic;
            8 covers model.num_levels up to 7).
        sample_rate: Waveform rate given to the codec (Mimi: 24000).
        min_duration: Shortest random crop in seconds (paper: 0, proposal: 1).
        max_duration: Longest crop in seconds (paper: 30).
        val_max_duration: Crop length for validation (first N seconds).
        batch_size: Examples per batch when `batch_seconds` is null.
        batch_seconds: Length-bucketed batches instead of a fixed batch size:
            crops of similar length are grouped so that examples x longest
            crop stays under this many seconds. Less padding (random 1-30 s
            crops waste ~47% at a fixed size) and a steady GPU memory use.
            `batch_size` then only caps the examples per batch.
        seed: Seed of the length-bucketing sampler (plus the epoch).
        num_workers: DataLoader worker processes (audio decode + resample).
    """

    def __init__(
        self,
        train_dir: str | list[str],
        val_dir: str | list[str] | None = None,
        sample_rate: int = 24000,
        min_duration: float = 1.0,
        max_duration: float = 30.0,
        val_max_duration: float = 10.0,
        batch_size: int = 8,
        batch_seconds: float | None = None,
        num_workers: int = 4,
        pin_memory: bool = True,
        seed: int = 0,
        use_cache: bool = True,
        cache_dir: str | None = None,
        codec_name: str = "kyutai/mimi",
        num_codebooks: int = 8,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.sample_rate = sample_rate
        self.train_dataset: AudioCropDataset | TokenCropDataset | None = None
        self.val_dataset: AudioCropDataset | TokenCropDataset | None = None

    @staticmethod
    def _as_list(dirs: str | list[str] | None) -> list[str]:
        if not dirs:
            return []
        return [dirs] if isinstance(dirs, str) else [str(d) for d in dirs]

    def cache_path(self, audio_dir: str) -> Path:
        """Token cache folder of one audio folder."""
        h = self.hparams
        if h.cache_dir is None:
            return Path(audio_dir) / ".soundstorm_tokens"
        resolved = str(Path(audio_dir).resolve())
        key = hashlib.sha1(resolved.lower().encode()).hexdigest()[:8]
        return Path(h.cache_dir) / f"{Path(resolved).name}-{key}"

    def _cached(self, dirs: str | list[str] | None) -> list[str]:
        """Folders to read: audio folders replaced by their token caches.

        Missing or unfinished caches are encoded first (resumable). Folders
        without audio and without a cache are left out.
        """
        h = self.hparams
        out = []
        for d in self._as_list(dirs):
            if is_token_dir(d):
                out.append(d)
                continue
            cache = self.cache_path(d)
            if not is_complete(cache):
                if not Path(d).is_dir():
                    state = "unfinished" if is_token_dir(cache) else "missing"
                    print(
                        f"[data] {d} not found and its cache {cache} is {state}: skipped",
                        flush=True,
                    )
                    continue
                from utils.pretokenize import pretokenize

                pretokenize(d, cache, codec=h.codec_name, num_codebooks=h.num_codebooks)
            meta = read_meta(cache)
            if meta["codec"] != h.codec_name or meta["num_codebooks"] < h.num_codebooks:
                raise ValueError(
                    f"cache {cache} holds {meta['codec']} / {meta['num_codebooks']} codebooks; "
                    f"delete it to re-encode with {h.codec_name} / {h.num_codebooks}"
                )
            out.append(str(cache))
        return out

    def prepare_data(self) -> None:
        """Builds the token caches once, before training (use_cache=True)."""
        h = self.hparams
        if h.use_cache:
            self._cached(h.train_dir)
            self._cached(h.val_dir)

    def _dirs(self, dirs):
        return self._cached(dirs) if self.hparams.use_cache else dirs

    def setup(self, stage: str | None = None) -> None:
        h = self.hparams
        if stage in ("fit", None) and self.train_dataset is None:
            self.train_dataset = self._dataset(
                self._dirs(h.train_dir),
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
        dirs = self._dirs(self._as_list(h.val_dir))
        if not dirs:
            return None
        if not any(Path(d).is_dir() for d in dirs):
            print(
                f"[data] val_dir {h.val_dir!r} not found: training without validation",
                flush=True,
            )
            return None
        try:
            return self._dataset(dirs, 0.0, h.val_max_duration, random_crop=False)
        except FileNotFoundError:
            print(
                f"[data] no audio in val_dir {h.val_dir!r}: training without validation",
                flush=True,
            )
            return None

    @staticmethod
    def uses_tokens(dirs: str | list[str] | None) -> bool:
        """True if the folders hold pre-tokenized codes (all or none must)."""
        if not dirs:
            return False
        dirs = [dirs] if isinstance(dirs, str) else list(dirs)
        kinds = {is_token_dir(d) for d in dirs if Path(d).is_dir()}
        if len(kinds) > 1:
            raise ValueError(f"mix of audio and token folders: {dirs}")
        return kinds == {True}

    def _dataset(
        self, dirs, min_duration: float, max_duration: float, random_crop: bool
    ):
        h = self.hparams
        if self.uses_tokens(dirs):
            return TokenCropDataset(dirs, min_duration, max_duration, random_crop)
        return AudioCropDataset(
            dirs, h.sample_rate, min_duration, max_duration, random_crop=random_crop
        )

    def _loader(self, dataset, shuffle: bool) -> DataLoader:
        h = self.hparams
        workers = h.num_workers
        if h.batch_seconds:
            batching = {
                "batch_sampler": LengthBucketSampler(
                    dataset,
                    h.batch_seconds,
                    shuffle=shuffle,
                    max_batch_size=h.batch_size if h.batch_size > 0 else None,
                    seed=h.seed,
                )
            }
        else:
            batching = {
                "batch_size": h.batch_size,
                "shuffle": shuffle,
                "drop_last": shuffle,
            }
        return DataLoader(
            dataset,
            **batching,
            num_workers=workers,
            pin_memory=h.pin_memory,
            persistent_workers=workers > 0,  # avoid re-spawning workers each epoch
            collate_fn=(
                collate_tokens
                if isinstance(dataset, TokenCropDataset)
                else collate_waveforms
            ),
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader | list:
        # An empty list tells Lightning there is no validation set.
        return self._loader(self.val_dataset, shuffle=False) if self.val_dataset else []

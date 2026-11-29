"""Pre-tokenized corpora: Mimi codes stored on disk instead of audio.

Layout written by `python -m utils.pretokenize` (one folder per source):

    <root>/soundstorm_tokens.json       codec name, codebooks, frame rate
    <root>/shard_00000.npy              uint16 (frames, codebooks), segments back to back
    <root>/shard_00000.index.npz        per segment: source relpath, offset, length
    ...

A segment is one audio file, or one chunk of a long file (each chunk is
encoded on its own). One hour of 8-codebook tokens is about 0.7 MB, so a
corpus that does not fit on disk as audio fits easily as tokens, and the
training step no longer runs the Mimi encoder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

META_NAME = "soundstorm_tokens.json"


def is_token_dir(path: str | Path) -> bool:
    return (Path(path) / META_NAME).is_file()


def read_meta(path: str | Path) -> dict:
    return json.loads((Path(path) / META_NAME).read_text(encoding="utf-8"))


def is_complete(path: str | Path) -> bool:
    """True once `utils.pretokenize` has encoded every file of the folder."""
    return is_token_dir(path) and bool(read_meta(path).get("complete"))


def shard_paths(root: Path) -> list[tuple[Path, Path]]:
    """(tokens.npy, index.npz) pairs of the shards that are complete."""
    pairs = []
    for index in sorted(root.glob("shard_*.index.npz")):
        tokens = index.with_name(index.name.replace(".index.npz", ".npy"))
        if tokens.is_file():
            pairs.append((tokens, index))
    return pairs


class TokenCropDataset(Dataset):
    """Random (train) or fixed (validation) windows of pre-tokenized segments.

    Same cropping rules as `AudioCropDataset`, counted in codec frames:
    a random length in [min_duration, max_duration] and a random offset, or
    the first `max_duration` seconds for validation.

    Every stored codebook is returned; the model uses the ones it needs.

    Args:
        root: Token folder or list of token folders.
    """

    def __init__(
        self,
        root: str | Path | list[str | Path],
        min_duration: float = 0.0,
        max_duration: float = 30.0,
        random_crop: bool = True,
    ) -> None:
        roots = (
            [Path(root)] if isinstance(root, (str, Path)) else [Path(r) for r in root]
        )
        self.random_crop = random_crop
        self.meta: dict | None = None

        shard_files: list[str] = []
        shard_ids, offsets, lengths = [], [], []
        for r in roots:
            if not is_token_dir(r):
                continue
            meta = read_meta(r)
            if self.meta is None:
                self.meta = meta
            elif (meta["codec"], meta["frame_rate"]) != (
                self.meta["codec"],
                self.meta["frame_rate"],
            ):
                raise ValueError(f"{r} was tokenized with a different codec")
            # Folders may differ in codebook count: keep the common prefix.
            self.meta["num_codebooks"] = min(
                self.meta["num_codebooks"], meta["num_codebooks"]
            )
            for tokens, index in shard_paths(r):
                with np.load(index) as idx:
                    shard_ids.append(
                        np.full(len(idx["offset"]), len(shard_files), np.int32)
                    )
                    offsets.append(idx["offset"].astype(np.int64))
                    lengths.append(idx["length"].astype(np.int64))
                shard_files.append(str(tokens))

        if self.meta is None or not shard_files:
            raise FileNotFoundError(f"No pre-tokenized shards under {root}")

        frame_rate = self.meta["frame_rate"]
        self.min_frames = max(1, round(min_duration * frame_rate))
        self.max_frames = max(self.min_frames, round(max_duration * frame_rate))
        shard_ids, offsets, lengths = (
            np.concatenate(a) for a in (shard_ids, offsets, lengths)
        )
        keep = lengths >= self.min_frames
        self.shard_files = shard_files
        self.shard_ids, self.offsets, self.lengths = (
            shard_ids[keep],
            offsets[keep],
            lengths[keep],
        )
        if len(self.lengths) == 0:
            raise FileNotFoundError(
                f"No segments of at least {min_duration}s under {root}"
            )
        self._arrays: dict[int, np.ndarray] = {}

    def __getstate__(self) -> dict:
        # Memory maps are opened lazily in every DataLoader worker.
        return {**self.__dict__, "_arrays": {}}

    def __len__(self) -> int:
        return len(self.lengths)

    def _shard(self, shard_id: int) -> np.ndarray:
        array = self._arrays.get(shard_id)
        if array is None:
            array = np.load(self.shard_files[shard_id], mmap_mode="r")
            self._arrays[shard_id] = array
        return array

    def crop_window(
        self, index: int, generator: torch.Generator | None = None
    ) -> tuple[int, int]:
        """(start, length) in frames."""
        total = int(self.lengths[index])
        max_len = min(total, self.max_frames)
        if not self.random_crop:
            return 0, max_len
        min_len = min(max_len, self.min_frames)
        length = int(torch.randint(min_len, max_len + 1, (1,), generator=generator))
        start = int(torch.randint(0, total - length + 1, (1,), generator=generator))
        return start, length

    def crop_seconds(self, index: int, length: int) -> float:
        return length / self.meta["frame_rate"]

    def __getitem__(self, item: int | tuple[int, int, int]) -> torch.Tensor:
        """Returns int64 codes (T, num_codebooks). `item` as in AudioCropDataset."""
        if isinstance(item, tuple):
            index, start, length = item
        else:
            index = item
            start, length = self.crop_window(index)
        begin = int(self.offsets[index]) + start
        codes = self._shard(int(self.shard_ids[index]))[
            begin : begin + length, : self.meta["num_codebooks"]
        ]
        return torch.from_numpy(codes.astype(np.int64))


def collate_tokens(items: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """{"codes": (B, T_max, K) long, right-padded with 0; "frame_lengths": (B,)}."""
    lengths = torch.tensor([c.shape[0] for c in items], dtype=torch.long)
    codes = torch.zeros(
        len(items), int(lengths.max()), items[0].shape[1], dtype=torch.long
    )
    for i, c in enumerate(items):
        codes[i, : c.shape[0]] = c
    return {"codes": codes, "frame_lengths": lengths}

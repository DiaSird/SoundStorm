"""Batches of similar length under a fixed audio budget ("token budget" batching).

With crops of random length (paper: U[0, 30 s]) and a fixed batch size, every
batch is padded to its longest crop: for U[1, 30 s] and 32 examples about 47%
of the computation is padding. This sampler draws each example's crop window
up front, groups windows of similar length and fills each batch up to
`max_seconds` of (padded) audio. Batches therefore hold many short crops or a
few long ones, waste little on padding, and keep GPU memory roughly constant.
That matters on Windows, where going over the GPU memory does not fail but
silently spills to system memory and runs ~40x slower.
"""

from __future__ import annotations

import torch
from torch.utils.data import Sampler


class LengthBucketSampler(Sampler[list[tuple[int, int, int]]]):
    """Yields batches of (index, start, length) for the crop datasets.

    Args:
        dataset: AudioCropDataset or TokenCropDataset (needs `crop_window`
            and `crop_seconds`).
        max_seconds: Budget per batch: examples x longest crop, in seconds.
        shuffle: Random windows and batch order (training). False keeps the
            dataset's fixed windows and a deterministic order (validation).
        pool_batches: Examples are sorted by length within pools of about this
            many batches; larger pools pad less but mix lengths less randomly.
        max_batch_size: Optional cap on examples per batch.
        seed: Base seed; the epoch is added (see `set_epoch`).
    """

    def __init__(
        self,
        dataset,
        max_seconds: float,
        shuffle: bool = True,
        pool_batches: int = 50,
        max_batch_size: int | None = None,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.max_seconds = max_seconds
        self.shuffle = shuffle
        self.pool_batches = pool_batches
        self.max_batch_size = max_batch_size
        self.seed = seed
        self.epoch = 0
        self._batches: list[list[tuple[int, int, int]]] | None = None

    def set_epoch(self, epoch: int) -> None:
        """Called by Lightning at the start of every epoch."""
        if epoch != self.epoch:
            self.epoch = epoch
            self._batches = None

    def _plan(self) -> list[list[tuple[int, int, int]]]:
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        n = len(self.dataset)
        order = (
            torch.randperm(n, generator=g).tolist() if self.shuffle else list(range(n))
        )
        items = []
        for i in order:
            start, length = self.dataset.crop_window(i, g if self.shuffle else None)
            items.append((self.dataset.crop_seconds(i, length), (i, start, length)))

        # The average number of examples per batch decides the pool size.
        mean = sum(s for s, _ in items) / max(n, 1)
        per_batch = max(1, int(self.max_seconds / max(mean, 1e-6)))
        pool = max(1, self.pool_batches * per_batch)

        batches: list[list[tuple[int, int, int]]] = []
        for p in range(0, n, pool):
            chunk = sorted(items[p : p + pool], key=lambda x: x[0])
            batch: list[tuple[int, int, int]] = []
            longest = 0.0
            for seconds, item in chunk:
                grown = max(longest, seconds)
                full = bool(batch) and (
                    grown * (len(batch) + 1) > self.max_seconds
                    or (
                        self.max_batch_size is not None
                        and len(batch) >= self.max_batch_size
                    )
                )
                if full:
                    batches.append(batch)
                    batch, grown = [], seconds
                batch.append(item)
                longest = grown
            if batch:
                batches.append(batch)
        if self.shuffle:
            perm = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[j] for j in perm]
        return batches

    def __iter__(self):
        batches = self._batches if self._batches is not None else self._plan()
        self._batches = None  # new random windows on the next pass
        yield from batches

    def __len__(self) -> int:
        # Planning fixes this pass's batches, so the length is exact.
        if self._batches is None:
            self._batches = self._plan()
        return len(self._batches)


def padding_fraction(batches, dataset) -> float:
    """Share of padded audio in `batches` (for tests and diagnostics)."""
    real = padded = 0.0
    for batch in batches:
        secs = [dataset.crop_seconds(i, length) for i, _, length in batch]
        real += sum(secs)
        padded += max(secs) * len(secs)
    return 1 - real / padded if padded else 0.0

"""Encode an audio corpus with Mimi once and store the codes (see dataloaders/tokens.py).

    python -m utils.pretokenize F:/datasets/small F:/tokens/librilight_small
    python -m utils.pretokenize F:/datasets/CommonVoice_ja F:/tokens/cv_ja --workers 6

Long files (Libri-Light chapters last many minutes) are split into chunks of
about `--chunk-seconds`, and each chunk is encoded on its own. SoundStorm crops
at most 30 s, so 60 s chunks lose nothing. Short files (Common Voice clips)
are batched together, sorted by length to keep the padding small. Mimi is
causal, so right padding does not change the codes of the real frames.

Resumable: the file list is frozen in `plan.txt` on the first run, and every
shard of `--files-per-shard` files is written atomically. A rerun skips the
finished shards. Files added after the first run are not picked up; use a new
output folder for them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataloaders.index import scan_audio
from dataloaders.tokens import META_NAME
from utils.audio import load_audio_segment, to_mono
from utils.resample import resample


class SegmentDataset(Dataset):
    """Decodes (path, start, length) segments to 24 kHz mono in DataLoader workers."""

    def __init__(
        self, segments: list[tuple[str, int, int, int]], sample_rate: int
    ) -> None:
        self.segments = segments  # (path, start, length, file_rate)
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, i: int) -> tuple[int, torch.Tensor]:
        path, start, length, _ = self.segments[i]
        try:
            wav, rate = load_audio_segment(path, start, length)
        except Exception as exc:  # noqa: BLE001 - one broken file must not stop the run
            print(f"[skip] {path}: {exc}", flush=True)
            return i, torch.zeros(0)

        return i, resample(to_mono(wav), rate, self.sample_rate)


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def split_file(frames: int, rate: int, chunk_seconds: float) -> list[tuple[int, int]]:
    """Equal chunks of about `chunk_seconds`: [(start, length)] in file samples."""
    n = max(1, round(frames / rate / chunk_seconds))
    bounds = [round(frames * k / n) for k in range(n + 1)]
    return [(a, b - a) for a, b in zip(bounds, bounds[1:])]


def load_plan(src: Path, out: Path, min_seconds: float) -> list[tuple[str, int, int]]:
    """[(abs path, frames, rate)], frozen in out/plan.txt on the first run."""
    plan = out / "plan.txt"
    paths, frames, rates = scan_audio(src)
    info = {p: (int(f), int(r)) for p, f, r in zip(paths, frames, rates)}

    if plan.is_file():
        rels = plan.read_text(encoding="utf-8").splitlines()
        planned = {str(src / rel) for rel in rels}
        new = sum(
            1 for p, (f, r) in info.items() if p not in planned and f >= min_seconds * r
        )
        if new > 0:
            print(f"[plan] {new} files are not in {plan} and are ignored", flush=True)
    else:
        rels = [
            os.path.relpath(p, src).replace(os.sep, "/")
            for p in paths
            if info[p][0] >= min_seconds * info[p][1]
        ]
        tmp = plan.with_suffix(".tmp")
        tmp.write_text("\n".join(rels) + "\n", encoding="utf-8")
        os.replace(tmp, plan)

    rows = []
    for rel in rels:
        path = str(src / rel)
        if path in info:
            rows.append((path, *info[path]))
        else:
            print(f"[plan] missing, skipped: {rel}", flush=True)

    return rows


def shard_segments(files, chunk_seconds: float) -> list[tuple[str, int, int, int]]:
    """(path, start, length, rate) of one shard, shortest first so that each
    Mimi batch holds similar lengths."""
    segments = [
        (path, start, length, rate)
        for path, frames, rate in files
        for start, length in split_file(frames, rate, chunk_seconds)
    ]
    segments.sort(key=lambda s: s[2] / s[3])
    return segments


def shard_arrays(segments, codes, src: Path, num_codebooks: int) -> tuple[np.ndarray, dict]:
    """Concatenate the codes of one shard and build its index."""
    keep = [i for i, c in enumerate(codes) if c is not None]
    lengths = np.array([codes[i].shape[0] for i in keep], np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    tokens = (
        np.concatenate([codes[i] for i in keep])
        if keep
        else np.zeros((0, num_codebooks), np.uint16)
    )
    index = {
        "rel": np.array(
            [os.path.relpath(segments[i][0], src).replace(os.sep, "/") for i in keep]
        ),
        "start": np.array([segments[i][1] for i in keep], np.int64),
        "offset": offsets,
        "length": lengths,
    }
    return tokens, index


def encode_shards(codec, shards, args, loader_kwargs, on_shard) -> None:
    """Encode several shards through ONE DataLoader.

    Spawning the decoding workers costs ~5 s each on Windows; a loader per
    shard spent ~20 s of every ~50 s shard on that. The workers now decode
    the next shard while the GPU finishes the current one.

    shards: [(k, segments)]; on_shard(k, tokens, index) is called in order.
    """
    flat = [seg for _, segs in shards for seg in segs]
    ends = np.cumsum([len(segs) for _, segs in shards]).tolist()
    loader = DataLoader(
        SegmentDataset(flat, codec.sample_rate), batch_size=None, **loader_kwargs
    )
    src = Path(args.src).resolve()
    codes: list[np.ndarray | None] = [None] * len(flat)
    budget = int(args.batch_seconds * codec.sample_rate)
    pending: list[tuple[int, torch.Tensor]] = []
    current = 0  # index into `shards`

    def flush() -> None:
        if not pending:
            return
        longest = max(w.shape[0] for _, w in pending)
        batch = torch.zeros(len(pending), longest, pin_memory=codec.device.type == "cuda")
        for row, (_, w) in enumerate(pending):
            batch[row, : w.shape[0]] = w
        out = codec.encode(
            batch.to(codec.device, non_blocking=True), args.num_codebooks
        ).cpu()  # (B, K, T)
        for row, (j, w) in enumerate(pending):
            t = codec.num_frames(w.shape[0])
            codes[j] = out[row, :, :t].T.numpy().astype(np.uint16)
        pending.clear()

    def finish(t: int) -> None:
        flush()
        k, segs = shards[t]
        begin = ends[t] - len(segs)
        tokens, index = shard_arrays(segs, codes[begin : ends[t]], src, args.num_codebooks)
        codes[begin : ends[t]] = [None] * len(segs)  # free memory
        on_shard(k, tokens, index)

    for j, wav in loader:  # items arrive in order
        while j >= ends[current]:
            finish(current)
            current += 1
        if wav.numel() < codec.frame_size:
            continue  # unreadable or shorter than one frame
        if (
            pending
            and (len(pending) + 1) * max(wav.shape[0], pending[-1][1].shape[0]) > budget
        ):
            flush()
        pending.append((j, wav))
    while current < len(shards):
        finish(current)
        current += 1


def save_shard(out: Path, k: int, tokens: np.ndarray, index: dict) -> None:
    """Tokens first, index last: the index file marks the shard as complete."""
    name = f"shard_{k:05d}"
    tmp = out / f"{name}.tmp.npy"
    np.save(tmp, tokens)
    os.replace(tmp, out / f"{name}.npy")
    tmp = out / f"{name}.index.tmp.npz"
    np.savez(tmp, **index)
    os.replace(tmp, out / f"{name}.index.npz")


def pretokenize(
    src: str | Path,
    out: str | Path,
    *,
    codec: str = "kyutai/mimi",
    num_codebooks: int = 8,
    chunk_seconds: float = 60.0,
    batch_seconds: float = 60.0,
    min_seconds: float = 0.5,
    files_per_shard: int = 2000,
    workers: int | None = None,
    device: str | None = None,
) -> None:
    """Encode every audio file under `src` into the token folder `out`.

    Resumes an unfinished run and marks the folder complete at the end
    (see `dataloaders.tokens.is_complete`). Also used by the data module to
    build its token cache (`data.use_cache`).

    workers: audio decoding processes; None = half the CPU threads (max 8).
    """
    if workers is None:
        workers = default_workers()
    args = SimpleNamespace(
        src=src,
        chunk_seconds=chunk_seconds,
        batch_seconds=batch_seconds,
        num_codebooks=num_codebooks,
    )
    src, out = Path(src).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / META_NAME
    old = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.is_file()
        else None
    )
    if old is not None and (old["codec"], old["num_codebooks"]) != (
        codec,
        num_codebooks,
    ):
        raise ValueError(
            f"{out} was started with {old['codec']} / {old['num_codebooks']} codebooks"
        )
    if old is not None and old.get("complete"):
        print(f"[tokens] {out} is complete", flush=True)
        return

    from utils.codec import MimiCodec

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mimi = MimiCodec(codec, device=device)
    meta = {
        "codec": codec,
        "num_codebooks": num_codebooks,
        "frame_rate": mimi.frame_rate,
        "sample_rate": mimi.sample_rate,
        "source": str(src),
    }
    if old is None:
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    files = load_plan(src, out, min_seconds)
    total_hours = sum(f / r for _, f, r in files) / 3600
    num_shards = math.ceil(len(files) / files_per_shard)
    print(
        f"[tokens] {src}: {len(files)} files, {total_hours:.1f} h -> {num_shards} shards in {out}",
        flush=True,
    )

    loader_kwargs = {
        "num_workers": workers,
        # Short clips (Common Voice) need a deep queue to keep the GPU busy.
        "prefetch_factor": 16 if workers else None,
    }
    todo = []
    for k in range(num_shards):
        if not (out / f"shard_{k:05d}.index.npz").is_file():
            part = files[k * files_per_shard : (k + 1) * files_per_shard]
            todo.append((k, shard_segments(part, chunk_seconds)))
    hours = {k: sum(s[2] / s[3] for s in segs) / 3600 for k, segs in todo}
    done_hours, t0, last = 0.0, time.time(), [time.time()]

    def on_shard(k: int, tokens: np.ndarray, index: dict) -> None:
        nonlocal done_hours
        save_shard(out, k, tokens, index)
        now = time.time()
        done_hours += hours[k]
        print(
            f"shard {k + 1}/{num_shards}: {hours[k]:.2f} h in {now - last[0]:.0f} s "
            f"({hours[k] * 3600 / max(now - last[0], 1e-6):.0f}x real time, "
            f"{done_hours:.1f} h this run, {now - t0:.0f} s)",
            flush=True,
        )
        last[0] = now

    if todo:
        encode_shards(mimi, todo, args, loader_kwargs, on_shard)

    # Written last: a complete folder is used as is, without scanning `src`.
    meta["complete"] = True
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp, meta_path)
    del mimi
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # Training in the same process (data.use_cache) logs its own peak.
        torch.cuda.reset_peak_memory_stats()
    print(f"[tokens] {out}: done", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("src", help="Audio folder (searched recursively)")
    p.add_argument("out", help="Output token folder")
    p.add_argument("--codec", default="kyutai/mimi")
    p.add_argument(
        "--num-codebooks",
        type=int,
        default=8,
        help="1 semantic + acoustic levels to keep",
    )
    p.add_argument(
        "--chunk-seconds",
        type=float,
        default=60.0,
        help="Long files are split into chunks of about this length",
    )
    p.add_argument(
        "--batch-seconds",
        type=float,
        default=60.0,
        help="Audio (incl. padding) per Mimi call; 60 fits a 6 GB GPU",
    )
    p.add_argument("--min-seconds", type=float, default=0.5, help="Skip shorter files")
    p.add_argument("--files-per-shard", type=int, default=2000)
    p.add_argument(
        "--workers", type=int, default=None, help="Audio decoding processes (default: half the CPU threads, max 8)"
    )
    p.add_argument("--device", default=None, help="Default: cuda if available")
    a = p.parse_args()
    try:
        pretokenize(
            a.src,
            a.out,
            codec=a.codec,
            num_codebooks=a.num_codebooks,
            chunk_seconds=a.chunk_seconds,
            batch_seconds=a.batch_seconds,
            min_seconds=a.min_seconds,
            files_per_shard=a.files_per_shard,
            workers=a.workers,
            device=a.device,
        )
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()

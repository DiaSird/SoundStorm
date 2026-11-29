import pytest
import math

import numpy as np
import soundfile as sf
import torch

from dataloaders.collate import collate_waveforms
from dataloaders.dataset import AudioCropDataset
from utils.resample import resample


def peak_frequency(wav: torch.Tensor, sr: int) -> float:
    spectrum = torch.fft.rfft(wav).abs()
    return float(spectrum.argmax()) * sr / wav.shape[-1]


def test_resample_keeps_frequency_and_length():
    sr_in, sr_out, n = 16000, 24000, 16000
    t = torch.arange(n) / sr_in
    wav = torch.sin(2 * math.pi * 440 * t)
    out = resample(wav, sr_in, sr_out)
    assert out.shape[-1] == math.ceil(n * sr_out / sr_in)
    assert abs(peak_frequency(out, sr_out) - 440) < 2
    # Interior amplitude is preserved (DC gain normalised to 1).
    assert abs(out[2000:-2000].abs().max().item() - 1.0) < 0.02


def test_resample_identity():
    wav = torch.randn(3, 100)
    assert resample(wav, 24000, 24000) is wav


def write_wav(path, seconds, sr, channels=1):
    data = np.random.uniform(-0.5, 0.5, size=(int(seconds * sr), channels)).astype(
        "float32"
    )
    sf.write(str(path), data, sr)


def test_dataset_random_crops(tmp_path):
    write_wav(tmp_path / "a.wav", 3.0, 16000, channels=2)  # stereo, 16 kHz
    (tmp_path / "sub").mkdir()
    write_wav(tmp_path / "sub" / "b.flac", 2.0, 24000)  # nested, FLAC
    write_wav(
        tmp_path / "short.wav", 0.5, 24000
    )  # shorter than min_duration -> skipped
    ds = AudioCropDataset(
        tmp_path, sample_rate=24000, min_duration=1.0, max_duration=2.5
    )
    assert len(ds) == 2
    for _ in range(20):
        for i in range(len(ds)):
            wav = ds[i]
            assert wav.ndim == 1
            assert 24000 * 1.0 - 2 <= wav.shape[0] <= 24000 * 2.5 + 2


def test_dataset_fixed_crop_and_collate(tmp_path):
    write_wav(tmp_path / "a.wav", 3.0, 24000)
    write_wav(tmp_path / "b.wav", 1.0, 24000)
    ds = AudioCropDataset(tmp_path, max_duration=2.0, random_crop=False)
    batch = collate_waveforms([ds[0], ds[1]])
    assert batch["wav"].shape == (2, 48000)
    assert batch["lengths"].tolist() == [48000, 24000]
    assert batch["wav"][1, 24000:].abs().sum() == 0


def test_index_cache_picks_up_new_and_changed_files(tmp_path):
    from dataloaders.index import MANIFEST_NAME

    write_wav(tmp_path / "a.wav", 2.0, 24000)
    write_wav(tmp_path / "short.wav", 0.5, 24000)
    assert len(AudioCropDataset(tmp_path, min_duration=1.0)) == 1
    assert (tmp_path / MANIFEST_NAME).is_file()

    # Warm cache: a new file is indexed, the short one is still skipped,
    # and the unfiltered manifest also serves a min_duration=0 dataset.
    write_wav(tmp_path / "sub_b.wav", 1.5, 16000)
    ds = AudioCropDataset(tmp_path, min_duration=1.0)
    assert len(ds) == 2
    assert sorted(int(r) for r in ds.file_rates) == [16000, 24000]
    assert len(AudioCropDataset(tmp_path, min_duration=0.0)) == 3

    # A rewritten file (new size) is re-read instead of served from cache.
    write_wav(tmp_path / "short.wav", 3.0, 24000)
    assert len(AudioCropDataset(tmp_path, min_duration=1.0)) == 3


def test_dataset_accepts_multiple_roots(tmp_path):
    for name in ("x", "y"):
        (tmp_path / name).mkdir()
        write_wav(tmp_path / name / "a.wav", 1.5, 24000)
    ds = AudioCropDataset([tmp_path / "x", tmp_path / "y", tmp_path / "missing"])
    assert len(ds) == 2


def write_token_dir(root, lengths, num_codebooks=8, frame_rate=12.5):
    import json

    from dataloaders.tokens import META_NAME

    root.mkdir(parents=True, exist_ok=True)
    (root / META_NAME).write_text(
        json.dumps(
            {
                "codec": "kyutai/mimi",
                "num_codebooks": num_codebooks,
                "frame_rate": frame_rate,
            }
        )
    )
    lengths = np.array(lengths, np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    # Frame t of every segment holds the value t, so crops can be checked.
    tokens = np.concatenate(
        [
            np.repeat(np.arange(n, dtype=np.uint16)[:, None], num_codebooks, 1)
            for n in lengths
        ]
    )
    np.save(root / "shard_00000.npy", tokens)
    np.savez(root / "shard_00000.index.npz", offset=offsets, length=lengths)


def test_token_dataset_crops_and_collate(tmp_path):
    from dataloaders.tokens import TokenCropDataset, collate_tokens

    write_token_dir(tmp_path / "a", [50, 5, 400])  # 4 s, 0.4 s (skipped), 32 s
    ds = TokenCropDataset(tmp_path / "a", min_duration=1.0, max_duration=10.0)
    assert len(ds) == 2
    for _ in range(20):
        for i in range(len(ds)):
            codes = ds[i]
            assert codes.shape[1] == 8 and 12 <= codes.shape[0] <= 125
            # Consecutive frames of one segment.
            assert torch.equal(codes[:, 0], codes[0, 0] + torch.arange(codes.shape[0]))

    val = TokenCropDataset(tmp_path / "a", max_duration=10.0, random_crop=False)
    assert [val[i].shape[0] for i in range(len(val))] == [50, 5, 125]
    batch = collate_tokens([val[0], val[2]])
    assert batch["codes"].shape == (2, 125, 8)
    assert batch["frame_lengths"].tolist() == [50, 125]


def test_datamodule_detects_token_folders(tmp_path):
    from dataloaders.datamodule import SoundStormDataModule

    write_token_dir(tmp_path / "tok", [100, 200])
    (
        write_wav(tmp_path / "wav" / "a.wav", 2.0, 24000)
        if (tmp_path / "wav").mkdir() is None
        else None
    )
    assert SoundStormDataModule.uses_tokens(str(tmp_path / "tok"))
    assert not SoundStormDataModule.uses_tokens(str(tmp_path / "wav"))
    with pytest.raises(ValueError):
        SoundStormDataModule.uses_tokens([str(tmp_path / "tok"), str(tmp_path / "wav")])
    dm = SoundStormDataModule(
        str(tmp_path / "tok"), str(tmp_path / "tok"), batch_size=2, num_workers=0
    )
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    assert set(batch) == {"codes", "frame_lengths"}


def test_length_bucket_sampler_budget_and_padding(tmp_path):
    from dataloaders.sampler import LengthBucketSampler, padding_fraction
    from dataloaders.tokens import TokenCropDataset

    rng = np.random.default_rng(0)
    write_token_dir(tmp_path / "t", rng.integers(13, 400, size=600).tolist())
    ds = TokenCropDataset(tmp_path / "t", min_duration=1.0, max_duration=30.0)
    sampler = LengthBucketSampler(ds, max_seconds=120.0, seed=1)
    batches = list(sampler)
    # Every example exactly once, every batch within the budget.
    assert sorted(i for b in batches for i, _, _ in b) == list(range(len(ds)))
    for b in batches:
        secs = [ds.crop_seconds(i, n) for i, _, n in b]
        assert len(b) == 1 or max(secs) * len(b) <= 120.0
    assert padding_fraction(batches, ds) < 0.1  # fixed batches of 32 waste ~47%
    # Windows are reused by the dataset, and a new pass draws new windows.
    i, start, n = batches[0][0]
    assert ds[(i, start, n)].shape[0] == n
    sampler.set_epoch(1)
    assert [b[0] for b in sampler] != [b[0] for b in batches]
    # Validation: fixed windows, deterministic order.
    val = TokenCropDataset(tmp_path / "t", max_duration=10.0, random_crop=False)
    v = LengthBucketSampler(val, max_seconds=60.0, shuffle=False)
    assert list(v) == list(v) and len(v) == len(list(v))


def test_datamodule_batch_seconds(tmp_path):
    from dataloaders.datamodule import SoundStormDataModule

    write_token_dir(tmp_path / "tok", [100, 200, 300, 50, 375] * 10)
    dm = SoundStormDataModule(str(tmp_path / "tok"), batch_seconds=60.0, num_workers=0)
    dm.setup("fit")
    for batch in dm.train_dataloader():
        b, t, _ = batch["codes"].shape
        assert b == 1 or b * t / 12.5 <= 60.0 + 1e-6


def test_datamodule_token_cache(tmp_path, monkeypatch):
    import json
    import shutil

    import utils.pretokenize
    from dataloaders.datamodule import SoundStormDataModule
    from dataloaders.dataset import AudioCropDataset
    from dataloaders.tokens import META_NAME, TokenCropDataset

    calls = []

    def fake_pretokenize(src, out, *, codec, num_codebooks):
        calls.append(str(src))
        write_token_dir(out, [100, 200], num_codebooks)
        meta = json.loads((out / META_NAME).read_text())
        (out / META_NAME).write_text(json.dumps({**meta, "complete": True}))

    monkeypatch.setattr(utils.pretokenize, "pretokenize", fake_pretokenize)
    for name in ("train", "val"):
        (tmp_path / name).mkdir()
        write_wav(tmp_path / name / "a.wav", 2.0, 24000)
    tok = tmp_path / "tok"
    write_token_dir(tok, [100])  # token folders are used as they are
    args = dict(
        train_dir=[str(tmp_path / "train"), str(tok)],
        val_dir=str(tmp_path / "val"),
        cache_dir=str(tmp_path / "cache"),
        batch_size=2,
        num_workers=0,
    )

    dm = SoundStormDataModule(**args)
    dm.prepare_data()
    dm.setup("fit")
    assert len(calls) == 2 and isinstance(dm.train_dataset, TokenCropDataset)
    assert dm.cache_path(str(tmp_path / "train")).parent == tmp_path / "cache"
    assert len(dm.train_dataset) == 3 and len(dm.val_dataset) == 2

    # Second run: the cache is reused, even without the audio.
    shutil.rmtree(tmp_path / "train")
    dm = SoundStormDataModule(**args)
    dm.prepare_data()
    dm.setup("fit")
    assert len(calls) == 2 and len(dm.train_dataset) == 3

    # use_cache=False: audio is read and encoded on the fly.
    dm = SoundStormDataModule(
        **{**args, "train_dir": str(tmp_path / "val"), "use_cache": False}
    )
    dm.prepare_data()
    dm.setup("fit")
    assert len(calls) == 2 and isinstance(dm.train_dataset, AudioCropDataset)

    # Default cache location: inside the audio folder.
    dm = SoundStormDataModule(str(tmp_path / "val"))
    assert (
        dm.cache_path(str(tmp_path / "val")) == tmp_path / "val" / ".soundstorm_tokens"
    )

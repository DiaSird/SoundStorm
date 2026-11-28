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

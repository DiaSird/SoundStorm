"""Text -> speech with Kyutai TTS (kyutai/tts-1.6b-en_fr), used as the
text-to-semantic stage of SoundStorm.

SoundStorm needs semantic tokens (Mimi codebook 0). The paper gets them from
text with SPEAR-TTS, which is not public. Here we synthesize the text with
Kyutai TTS and the web UI encodes the waveform with Mimi to take codebook 0.
The voice of this TTS output is not kept: SoundStorm re-renders the speech
with the voice prompt.

The `moshi` package pins versions (torch<2.10, huggingface-hub<1.0, ...) that
conflict with the main environment, so this script runs in its own venv,
tts/.venv, built from tts/pyproject.toml (moshi = the tts/moshi git submodule):

    git submodule update --init tts/moshi
    cd tts && uv sync

Usage (one dialogue turn per "|", speakers alternate between the voices):
    tts/.venv/Scripts/python tts/kyutai_tts.py --text "Hello there. | Hi, how are you?" --out out.wav
    tts/.venv/Scripts/python tts/kyutai_tts.py --text-file script.txt --voices VOICE_A,VOICE_B --out out.wav

The web UI runs it as a subprocess, so the GPU memory of the 1.6B model
(bfloat16, about 4 GB peak) is released as soon as it exits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# moshi wraps some modules in torch.compile, which needs Triton (not available
# on Windows). Must be set before moshi is imported.
os.environ.setdefault("NO_TORCH_COMPILE", "1")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

# Two voices of one Expresso conversation (two different speakers), so
# alternating turns sound like a dialogue. Any name from the
# kyutai/tts-voices repository works (without the ".<sig>@<epoch>.safetensors" suffix).
DEFAULT_VOICES = (
    "expresso/ex03-ex01_happy_001_channel1_334s.wav",
    "expresso/ex03-ex01_happy_001_channel2_257s.wav",
)


def split_turns(text: str) -> list[str]:
    """'A | B | C' -> ['A', 'B', 'C'] (empty turns are dropped)."""
    return [turn.strip() for turn in text.split("|") if turn.strip()]


def load_model(device: str, dtype: torch.dtype, n_q: int, temp: float, cfg_coef: float):
    """Download (first run only) and build the TTS model."""
    from moshi.models.loaders import CheckpointInfo
    from moshi.models.tts import DEFAULT_DSM_TTS_REPO, TTSModel

    info = CheckpointInfo.from_hf_repo(DEFAULT_DSM_TTS_REPO)
    return TTSModel.from_checkpoint_info(
        info, n_q=n_q, temp=temp, cfg_coef=cfg_coef, device=device, dtype=dtype
    )


@torch.no_grad()
def synthesize(model, turns: list[str], voices: list[str]) -> np.ndarray:
    """Generate one dialogue. Returns a float32 waveform at model.mimi.sample_rate.

    Turn i is spoken by voices[i % len(voices)]: the model's script format
    starts with the main speaker and switches speaker at every turn.
    """
    # The model was trained with CFG distillation: the CFG strength is passed
    # as a conditioning value instead of running two forward passes.
    cfg_conditioning = None
    if model.valid_cfg_conditionings:
        cfg_conditioning = model.cfg_coef
        model.cfg_coef = 1.0

    entries = model.prepare_script(turns, padding_between=1)
    voice_paths = (
        [model.get_voice_path(v) for v in voices] if model.multi_speaker else []
    )
    attributes = model.make_condition_attributes(voice_paths, cfg_conditioning)
    prefixes = None

    if not model.multi_speaker:  # single-speaker checkpoints use an audio prefix
        prefixes = [model.get_prefix(model.get_voice_path(voices[0]))]

    result = model.generate(
        [entries],
        [attributes],
        prefixes=prefixes,
        cfg_is_no_prefix=cfg_conditioning is None,
        cfg_is_no_text=cfg_conditioning is None,
    )

    # frames[:, 0] is the text stream; frames[:, 1:] are the Mimi codes. Audio
    # lags the text by `delay_steps`, so decoding starts there.
    mimi = model.mimi

    chunks = []
    with mimi.streaming(1):
        for frame in result.frames[model.delay_steps :]:
            chunks.append(mimi.decode(frame[:, 1:]))

    wav = torch.cat(chunks, dim=-1)[0, 0]

    end_step = result.end_steps[0]
    if end_step is not None:  # cut the trailing silence after the last word
        wav = wav[
            : int(mimi.sample_rate * (end_step + model.final_padding) / mimi.frame_rate)
        ]

    if prefixes is not None:
        wav = wav[int(mimi.sample_rate * prefixes[0].shape[-1] / mimi.frame_rate) :]

    return wav.clamp(-1, 1).float().cpu().numpy()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help='Script, turns separated by "|"')
    src.add_argument("--text-file", type=Path, help="UTF-8 file with the script")
    p.add_argument(
        "--voices",
        default=",".join(DEFAULT_VOICES),
        help="Comma-separated voice names, one per speaker (turns alternate)",
    )
    p.add_argument("--out", type=Path, required=True, help="Output WAV (24 kHz mono)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--fp16",
        action="store_true",
        help="float16 instead of bfloat16 (pre-Ampere GPUs)",
    )
    p.add_argument(
        "--nq", type=int, default=32, help="Mimi codebooks generated (8..32)"
    )
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--cfg-coef", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    text = (
        args.text
        if args.text is not None
        else args.text_file.read_text(encoding="utf-8")
    )
    turns = split_turns(text)

    if not turns:
        sys.exit("empty text")

    voices = [v.strip() for v in args.voices.split(",") if v.strip()]
    torch.manual_seed(args.seed)

    start = time.perf_counter()
    model = load_model(
        args.device,
        torch.float16 if args.fp16 else torch.bfloat16,
        args.nq,
        args.temp,
        args.cfg_coef,
    )

    loaded = time.perf_counter()
    wav = synthesize(model, turns, voices)
    done = time.perf_counter()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), wav, model.mimi.sample_rate)
    peak_gb = (
        torch.cuda.max_memory_allocated() / 2**30
        if args.device.startswith("cuda")
        else 0.0
    )

    # Last stdout line is machine-readable for the web UI.
    print(
        json.dumps(
            {
                "out": str(args.out),
                "duration_s": round(len(wav) / model.mimi.sample_rate, 2),
                "turns": len(turns),
                "load_s": round(loaded - start, 1),
                "tts_s": round(done - loaded, 1),
                "peak_gpu_gb": round(peak_gb, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

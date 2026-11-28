"""Generate audio with a trained SoundStorm checkpoint (command line).

Semantic tokens are taken from `--input` (Mimi codebook 0). SoundStorm
generates the acoustic codebooks, and Mimi decodes them back to audio.
With `--prompt`, the prompt's tokens are prepended (paper: voice prompting),
so the output keeps the prompt speaker's voice and recording conditions.
For a browser UI, run `python web_ui/server.py` instead.

Usage:
    python generate.py --ckpt lightning_logs/version_0/checkpoints/last.ckpt \
        --input speech.wav --prompt speaker.wav --output outputs/generated.wav
"""

from __future__ import annotations

import argparse

import torch

from utils.audio import load_audio_segment, save_audio, to_mono
from utils.inference import GenerationParams, SoundStormEngine


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt", required=True, help="Lightning checkpoint (.ckpt)")
    p.add_argument(
        "--input", required=True, help="Audio file providing the semantic tokens"
    )
    p.add_argument("--prompt", default=None, help="Optional voice-prompt audio file")
    p.add_argument(
        "--prompt_seconds",
        type=float,
        default=0.0,
        help="Without --prompt: use the first N seconds of --input as prompt",
    )
    p.add_argument("--output", default="outputs/generated.wav")
    p.add_argument("--first_level_steps", type=int, default=16, help="Paper: 16")
    p.add_argument("--other_level_steps", type=int, default=1, help="Paper: 1")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument(
        "--greedy_last_step",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Argmax at the last iteration of each level (paper: on)",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_for_engine(engine: SoundStormEngine, path: str) -> torch.Tensor:
    waveform, sample_rate = load_audio_segment(path)
    return engine.prepare(to_mono(waveform), sample_rate)


def main() -> None:
    args = parse_args()
    engine = SoundStormEngine(args.ckpt, device=args.device)
    content = load_for_engine(engine, args.input)
    prompt = load_for_engine(engine, args.prompt) if args.prompt else None
    params = GenerationParams(
        first_level_steps=args.first_level_steps,
        other_level_steps=args.other_level_steps,
        temperature=args.temperature,
        greedy_last_step=args.greedy_last_step,
        seed=args.seed,
        prompt_seconds=args.prompt_seconds,
    )
    result = engine.generate(content, prompt, params)
    save_audio(args.output, result.generated, engine.sample_rate)
    print(f"Saved {args.output}  {result.stats}")


if __name__ == "__main__":
    main()

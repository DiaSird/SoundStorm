"""Training entry point.

Usage:
    python train.py fit -c configs/soundstorm_small.yaml
    python train.py fit -c configs/soundstorm_paper.yaml
    python train.py fit -c configs/soundstorm_small.yaml --data.train_dir=/path/to/wavs

Resume an interrupted run (model, optimizer, scheduler and step are restored):
    python train.py fit -c <same config.yaml> --ckpt_path <run>/checkpoints/last.ckpt
Ctrl+C saves <checkpoints>/interrupted.ckpt before exiting (see utils/callbacks.py).

Only build the Mimi token cache of the config's audio folders (data.use_cache),
without training; `fit` later starts training right away:
    python train.py cache -c configs/soundstorm_small_6GB.yaml
"""

import io
import sys

import torch
from pytorch_lightning.cli import LightningCLI

from dataloaders import SoundStormDataModule
from models import SoundStormModule
from utils.callbacks import GpuMemoryGuard, GracefulStop, ValidationOptional


class SoundStormCLI(LightningCLI):
    def add_arguments_to_parser(self, parser) -> None:
        # The token cache (data.use_cache) is encoded with the model's codec.
        parser.link_arguments("model.codec_name", "data.codec_name")


def main() -> None:
    # Windows consoles may default to cp932/cp1252, which cannot print the
    # progress bar's unicode characters. Force UTF-8 for stdout/stderr.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # Use TF32 tensor cores for float32 matmuls on Ampere+ GPUs.
    torch.set_float32_matmul_precision("high")
    if len(sys.argv) > 1 and sys.argv[1] == "cache":
        build_cache(sys.argv[2:])
        return
    SoundStormCLI(
        SoundStormModule,
        SoundStormDataModule,
        save_config_kwargs={"overwrite": True},
        # Added on top of the callbacks listed in the YAML: GracefulStop saves
        # interrupted.ckpt on Ctrl+C or when the web UI requests a stop;
        # ValidationOptional keeps checkpoints working without a val set.
        # GpuMemoryGuard warns when GPU memory spills to system RAM (Windows).
        trainer_defaults={
            "callbacks": [GracefulStop(), ValidationOptional(), GpuMemoryGuard()]
        },
    )


def build_cache(args: list[str]) -> None:
    """Parse the same config as `fit` and run only the data preparation."""
    cli = SoundStormCLI(
        SoundStormModule, SoundStormDataModule, args=args, run=False,
        save_config_callback=None,
    )
    if not cli.datamodule.hparams.use_cache:
        print("[cache] data.use_cache is false: nothing to build", flush=True)
        return
    cli.datamodule.prepare_data()
    print("[cache] all token caches are complete", flush=True)


# The guard is required on Windows: DataLoader workers are started with
# "spawn" and re-import this file.
if __name__ == "__main__":
    main()

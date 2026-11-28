"""Training entry point.

Usage:
    python train.py fit -c configs/soundstorm_small.yaml
    python train.py fit -c configs/soundstorm_paper.yaml
    python train.py fit -c configs/soundstorm_small.yaml --data.train_dir=/path/to/wavs

Resume an interrupted run (model, optimizer, scheduler and step are restored):
    python train.py fit -c <same config.yaml> --ckpt_path <run>/checkpoints/last.ckpt
Ctrl+C saves <checkpoints>/interrupted.ckpt before exiting (see utils/callbacks.py).
"""

import io
import sys

import torch
from pytorch_lightning.cli import LightningCLI

from dataloaders import SoundStormDataModule
from models import SoundStormModule
from utils.callbacks import GracefulStop, ValidationOptional


def main() -> None:
    # Windows consoles may default to cp932/cp1252, which cannot print the
    # progress bar's unicode characters. Force UTF-8 for stdout/stderr.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # Use TF32 tensor cores for float32 matmuls on Ampere+ GPUs.
    torch.set_float32_matmul_precision("high")
    LightningCLI(
        SoundStormModule,
        SoundStormDataModule,
        save_config_kwargs={"overwrite": True},
        # Added on top of the callbacks listed in the YAML: GracefulStop saves
        # interrupted.ckpt on Ctrl+C or when the web UI requests a stop;
        # ValidationOptional keeps checkpoints working without a val set.
        trainer_defaults={"callbacks": [GracefulStop(), ValidationOptional()]},
    )


# The guard is required on Windows: DataLoader workers are started with
# "spawn" and re-import this file.
if __name__ == "__main__":
    main()

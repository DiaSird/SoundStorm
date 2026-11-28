"""Training callbacks that make long runs safe to interrupt and resume."""

from __future__ import annotations

import os
from pathlib import Path

import pytorch_lightning as pl

INTERRUPTED_NAME = "interrupted.ckpt"


class GracefulStop(pl.Callback):
    """Save a checkpoint and stop cleanly instead of losing progress.

    Triggers:
      - Ctrl+C (KeyboardInterrupt) in the terminal.
      - A "stop file" appearing. The web UI sets the environment variable
        SOUNDSTORM_STOP_FILE to a path and creates that file to request a stop.

    The checkpoint is written as `interrupted.ckpt` next to the other
    checkpoints. Resume with:
        python train.py fit -c <config.yaml> --ckpt_path <.../interrupted.ckpt>
    It contains the model, optimizer, LR scheduler and step counter.
    """

    ENV_VAR = "SOUNDSTORM_STOP_FILE"

    def __init__(self, check_every_n_steps: int = 5) -> None:
        self.check_every_n_steps = check_every_n_steps
        stop_file = os.environ.get(self.ENV_VAR)
        self.stop_file = Path(stop_file) if stop_file else None

    @staticmethod
    def checkpoint_path(trainer: pl.Trainer) -> Path:
        callback = trainer.checkpoint_callback
        if callback is not None and getattr(callback, "dirpath", None):
            return Path(callback.dirpath) / INTERRUPTED_NAME
        return Path(trainer.default_root_dir) / "checkpoints" / INTERRUPTED_NAME

    def save(self, trainer: pl.Trainer) -> None:
        path = self.checkpoint_path(trainer)
        path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(path))
        print(f"[GracefulStop] saved {path} at step {trainer.global_step}", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if self.stop_file is None or trainer.global_step % self.check_every_n_steps:
            return
        if self.stop_file.exists():
            self.stop_file.unlink(missing_ok=True)
            self.save(trainer)
            trainer.should_stop = True

    def on_exception(self, trainer, pl_module, exception: BaseException) -> None:
        if isinstance(exception, KeyboardInterrupt) and trainer.global_step > 0:
            self.save(trainer)


class ValidationOptional(pl.Callback):
    """Keep checkpointing working when the run has no validation set.

    A ModelCheckpoint that monitors "val/..." would never find its metric
    without validation, so it would never save. In that case it is switched
    to "save the newest checkpoint" (monitor=None, save_top_k=1).
    """

    def setup(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str
    ) -> None:
        datamodule = getattr(trainer, "datamodule", None)
        if stage != "fit" or getattr(datamodule, "val_dataset", True) is not None:
            return
        for callback in trainer.checkpoint_callbacks:
            monitor = getattr(callback, "monitor", None)
            if monitor and monitor.startswith("val"):
                print(
                    f"[ValidationOptional] no validation set: ModelCheckpoint(monitor={monitor!r})"
                    " now keeps the newest checkpoint instead",
                    flush=True,
                )
                callback.monitor = None
                callback.save_top_k = 1
                # Normally it saves after validation; without one, save at epoch end.
                callback._save_on_train_epoch_end = True

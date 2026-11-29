"""LightningModule: on-the-fly Mimi tokenization, masking, loss, optimizer."""

from __future__ import annotations

from functools import partial

import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from models.conformer import ConvNorm
from models.masking import MaskedBatch, sample_training_mask
from models.scheduler import warmup_cosine
from models.soundstorm import SoundStorm


class SoundStormModule(pl.LightningModule):
    """Trains SoundStorm on batches of raw waveforms.

    Each batch arrives as {"wav": (B, S), "lengths": (B,)}. After it has been
    moved to the GPU, a frozen Mimi codec converts it to tokens:
    codebook 0 -> semantic conditioning, codebooks 1..Q -> acoustic targets.

    Args (model):
        num_levels: Acoustic RVQ levels Q (Mimi codebooks 1..Q).
        codebook_size / semantic_vocab_size: Mimi vocabularies (2048).
        dim, depth, num_heads, ff_dim, kernel_size, dropout: Conformer size.
        conv_norm: "batch_norm" (paper) or "layer_norm" (proposal).
        ensure_masked_token: False (paper) or True (proposal, see masking.py).
    Args (codec):
        codec_name: Hugging Face id of the Mimi checkpoint.
        codec_batch_size: Waveforms encoded by Mimi at once (limits GPU memory).
    Args (optimization, AdamW + warmup + cosine):
        lr, betas, weight_decay, warmup_steps, min_lr_ratio.
        total_steps: Length of the cosine schedule. None = use the trainer's
            estimate (max_steps or max_epochs * steps per epoch).
        val_mask_seed: Seed for validation masks, so val/loss is comparable.
    """

    def __init__(
        self,
        num_levels: int = 7,
        codebook_size: int = 2048,
        semantic_vocab_size: int = 2048,
        dim: int = 512,
        depth: int = 8,
        num_heads: int = 8,
        ff_dim: int = 2048,
        kernel_size: int = 5,
        dropout: float = 0.1,
        conv_norm: ConvNorm = "layer_norm",
        ensure_masked_token: bool = True,
        codec_name: str = "kyutai/mimi",
        codec_batch_size: int = 2,
        lr: float = 5e-4,
        betas: tuple[float, float] = (0.9, 0.98),
        weight_decay: float = 0.01,
        warmup_steps: int = 2000,
        min_lr_ratio: float = 0.01,
        total_steps: int | None = None,
        val_mask_seed: int = 1234,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = SoundStorm(
            num_levels=num_levels,
            codebook_size=codebook_size,
            semantic_vocab_size=semantic_vocab_size,
            dim=dim,
            depth=depth,
            num_heads=num_heads,
            ff_dim=ff_dim,
            kernel_size=kernel_size,
            dropout=dropout,
            conv_norm=conv_norm,
        )
        # Created lazily on first use; deliberately not an nn.Module attribute.
        self._codec = None

    # ------------------------------------------------------------------ codec
    @property
    def codec(self):
        """Frozen MimiCodec on the same device as this module."""
        if self._codec is None:
            from utils.codec import MimiCodec

            self._codec = MimiCodec(self.hparams.codec_name, device=self.device)
        elif self._codec.device != self.device:
            self._codec.to(self.device)
        return self._codec

    def on_fit_start(self) -> None:
        """Check that the data pipeline and the codec agree on the sample rate."""
        datamodule = getattr(self.trainer, "datamodule", None)
        dataset = getattr(datamodule, "train_dataset", None)
        meta = getattr(dataset, "meta", None)
        if meta is not None:  # pre-tokenized: the codec is not needed for training
            if meta["codec"] != self.hparams.codec_name:
                raise ValueError(
                    f"tokens were made with {meta['codec']}, model.codec_name is {self.hparams.codec_name}"
                )
            if meta["num_codebooks"] < 1 + self.hparams.num_levels:
                raise ValueError(
                    f"tokens hold {meta['num_codebooks']} codebooks, "
                    f"model.num_levels={self.hparams.num_levels} needs {1 + self.hparams.num_levels}"
                )
            return
        data_sr = getattr(datamodule, "sample_rate", None)

        if data_sr is not None and data_sr != self.codec.sample_rate:
            raise ValueError(
                f"data.sample_rate={data_sr} but the codec expects {self.codec.sample_rate}"
            )

    @torch.no_grad()
    def tokenize(
        self, wav: torch.Tensor, lengths: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Waveforms -> semantic (B, T), acoustic (B, T, Q), padding_mask (B, T)."""
        # Encode in small chunks: Mimi's activations for 8 x 30 s at once do
        # not fit in 6 GB of GPU memory.
        chunk = self.hparams.codec_batch_size
        codes = torch.cat(
            [
                self.codec.encode(part, num_quantizers=1 + self.hparams.num_levels)
                for part in wav.split(chunk)
            ]
        )  # (B, K, T)

        num_frames = codes.shape[-1]
        frame_lengths = self.codec.num_frames(lengths).clamp(1, num_frames)
        padding_mask = (
            torch.arange(num_frames, device=wav.device)[None, :]
            < frame_lengths[:, None]
        )

        return {
            "semantic": codes[:, 0],
            "acoustic": codes[:, 1:].transpose(1, 2).contiguous(),
            "padding_mask": padding_mask,
        }

    def on_after_batch_transfer(self, batch: dict, dataloader_idx: int) -> dict:
        """Lightning hook: runs on the GPU right after the batch is moved there."""
        if "codes" in batch:  # pre-tokenized (B, T, K)
            codes, lengths = batch["codes"], batch["frame_lengths"]
            padding_mask = (
                torch.arange(codes.shape[1], device=codes.device)[None, :]
                < lengths[:, None]
            )
            return {
                "semantic": codes[..., 0],
                "acoustic": codes[..., 1 : 1 + self.hparams.num_levels].contiguous(),
                "padding_mask": padding_mask,
            }
        return self.tokenize(batch["wav"], batch["lengths"])

    # ------------------------------------------------------------------- loss
    def masked_level_loss(
        self, hidden: torch.Tensor, targets: torch.Tensor, masked: MaskedBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-entropy on the masked tokens of each example's level q only.

        Every example may use a different level, so we gather the masked
        positions level by level and apply only the matching head. This also
        avoids computing logits for unmasked positions.

        Returns:
            loss: Mean cross-entropy over all masked tokens in the batch.
            accuracy: Fraction of masked tokens predicted correctly (argmax).
        """
        total_loss = hidden.new_zeros((), dtype=torch.float32)
        num_correct = hidden.new_zeros((), dtype=torch.float32)

        num_tokens = 0
        for level in range(self.hparams.num_levels):
            positions = masked.loss_mask & (masked.levels == level)[:, None]  # (B, T)
            count = int(positions.sum())
            if count == 0:
                continue

            logits = self.model.logits(hidden[positions], level).float()  # (N, C)
            target = targets[..., level][positions]  # (N,)
            total_loss = total_loss + F.cross_entropy(logits, target, reduction="sum")

            num_correct = num_correct + (logits.argmax(-1) == target).sum()
            num_tokens += count

        if num_tokens == 0:
            # Possible with ensure_masked_token=False. Multiply by zero to keep
            # the graph connected so every parameter still receives a gradient.
            return hidden.sum() * 0.0, num_correct
        return total_loss / num_tokens, num_correct / num_tokens

    def shared_step(self, batch: dict, generator: torch.Generator | None = None):
        masked = sample_training_mask(
            batch["acoustic"],
            batch["padding_mask"],
            mask_id=self.model.mask_id,
            ensure_masked_token=self.hparams.ensure_masked_token,
            generator=generator,
        )
        hidden = self.model(batch["semantic"], masked.inputs, batch["padding_mask"])
        return self.masked_level_loss(hidden, batch["acoustic"], masked)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss, acc = self.shared_step(batch)
        batch_size = batch["semantic"].shape[0]
        self.log("train/loss", loss, prog_bar=True, batch_size=batch_size)
        self.log("train/acc", acc, batch_size=batch_size)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        # Fixed seed per batch -> the same masks every validation run.
        generator = torch.Generator().manual_seed(
            self.hparams.val_mask_seed + batch_idx
        )
        loss, acc = self.shared_step(batch, generator)
        batch_size = batch["semantic"].shape[0]
        self.log("val/loss", loss, prog_bar=True, batch_size=batch_size, sync_dist=True)
        self.log("val/acc", acc, batch_size=batch_size, sync_dist=True)

    # -------------------------------------------------------------- optimizer
    def parameter_groups(self) -> list[dict]:
        """Apply weight decay to matrices only (not to biases or norm scales)."""
        decay, no_decay = [], []
        for param in self.model.parameters():
            if not param.requires_grad:
                continue
            (decay if param.ndim >= 2 else no_decay).append(param)
        return [
            {"params": decay, "weight_decay": self.hparams.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameter_groups(), lr=self.hparams.lr, betas=tuple(self.hparams.betas)
        )
        total_steps = self.hparams.total_steps or int(
            self.trainer.estimated_stepping_batches
        )
        schedule = partial(
            warmup_cosine,
            warmup_steps=self.hparams.warmup_steps,
            total_steps=total_steps,
            min_lr_ratio=self.hparams.min_lr_ratio,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

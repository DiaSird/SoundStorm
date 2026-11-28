"""Rough GPU memory estimate for a training config (shown as a bar in the UI).

The peak of one training step is the larger of two phases:

1. Tokenization: frozen Mimi encodes `codec_batch_size` waveforms at a time.
2. Model step: forward + backward of SoundStorm on the longest possible batch.

Both phases also hold the static memory: Mimi weights, SoundStorm weights and
the two AdamW moment buffers (fp32). The constants below were measured on an
RTX 3060 (torch 2.15, bf16-mixed) with torch.cuda.max_memory_allocated and
match measured peaks within ~5% for dims 256-1024 and depths 4-12.
"""

from __future__ import annotations

import inspect
import math

import torch
import yaml

from api_error import ApiError

GB = 2**30
FRAME_RATE = 12.5  # Mimi frames per second

CODEC_WEIGHTS_GB = 0.36
CODEC_GB_PER_WAV_SECOND = 0.023  # Mimi encode activations
TOKEN_LAYER_GB = 4.77e-5  # per frame per layer at dim 512 / ff_dim 2048 (bf16)
ATTENTION_GB = 6.94e-9  # per (frame^2 x head x layer); scores are materialized
ACTIVATION_OFFSET_GB = -0.122
FP32_ACTIVATION_FACTOR = 1.45  # "32-true" activations vs bf16-mixed
CUDA_CONTEXT_GB = 0.3  # driver context, not seen by the PyTorch allocator
ALLOCATOR_OVERHEAD = 1.06  # reserved vs allocated (fragmentation)


def _defaults(cls) -> dict:
    return {
        name: p.default
        for name, p in inspect.signature(cls.__init__).parameters.items()
        if p.default is not inspect.Parameter.empty
    }


def count_parameters(model_args: dict) -> int:
    """Exact SoundStorm parameter count, built on the meta device (no memory)."""
    from models.soundstorm import SoundStorm

    keys = inspect.signature(SoundStorm.__init__).parameters
    kwargs = {k: v for k, v in model_args.items() if k in keys}
    with torch.device("meta"):
        model = SoundStorm(**kwargs)
    return sum(p.numel() for p in model.parameters())


def gpu_info() -> list[dict]:
    if not torch.cuda.is_available():
        return []
    gpus = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        gpus.append(
            {"index": index, "name": props.name, "total_gb": props.total_memory / GB}
        )
    return gpus


def _precision_kind(precision) -> str:
    text = str(precision if precision is not None else "32-true")
    if text.startswith("64"):
        return "64"
    if text.startswith("32") or text == "transformer-engine-float16":
        return "32"
    return "16"  # 16-mixed, bf16-mixed, 16-true, bf16-true, ...


def estimate(text: str) -> dict:
    """Parse a config YAML and estimate the peak GPU memory of one GPU in GB."""
    from dataloaders.datamodule import SoundStormDataModule
    from models.lightning_module import SoundStormModule

    try:
        config = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ApiError("yaml_error", str(exc)) from exc

    if not isinstance(config, dict):
        raise ApiError("yaml_error", "top level must be a mapping")

    section = lambda name: (
        config.get(name) if isinstance(config.get(name), dict) else {}
    )  # noqa: E731
    trainer = section("trainer")
    model = {**_defaults(SoundStormModule), **section("model")}
    data = {**_defaults(SoundStormDataModule), **section("data")}

    gpus = gpu_info()
    accelerator = str(trainer.get("accelerator", "auto")).lower()
    uses_gpu = bool(gpus) and accelerator in ("auto", "gpu", "cuda")

    # Which GPUs Lightning will use (each one holds a full copy -> same estimate).
    devices = trainer.get("devices", "auto")
    if isinstance(devices, list):
        gpu_indices = [d for d in devices if isinstance(d, int)]
    elif isinstance(devices, int) and devices > 0:
        gpu_indices = list(range(devices))
    else:  # "auto", -1, "-1": every visible GPU
        gpu_indices = list(range(len(gpus)))

    gpu_indices = [i for i in gpu_indices if 0 <= i < len(gpus)] or [0]

    try:
        params = count_parameters(model)
        batch = int(data["batch_size"])
        frames = math.ceil(float(data["max_duration"]) * FRAME_RATE)
        depth, heads = int(model["depth"]), int(model["num_heads"])
        width = (int(model["dim"]) + int(model["ff_dim"]) / 4) / 1024
        codec_batch = max(1, min(int(model["codec_batch_size"]), batch))
        max_duration = float(data["max_duration"])
    except (TypeError, ValueError, KeyError) as exc:
        raise ApiError("estimate_failed", str(exc)) from exc

    kind = _precision_kind(trainer.get("precision"))
    param_bytes = 8 if kind == "64" else 4
    act_factor = {
        "16": 1.0,
        "32": FP32_ACTIVATION_FACTOR,
        "64": 2 * FP32_ACTIVATION_FACTOR,
    }[kind]

    weights = params * param_bytes / GB
    optimizer = 2 * params * param_bytes / GB  # AdamW exp_avg + exp_avg_sq
    grads = params * param_bytes / GB
    activations = act_factor * max(
        0.0,
        batch * frames * depth * width * TOKEN_LAYER_GB
        + batch * frames**2 * heads * depth * ATTENTION_GB
        + ACTIVATION_OFFSET_GB,
    )
    codec_act = codec_batch * max_duration * CODEC_GB_PER_WAV_SECOND
    static = CODEC_WEIGHTS_GB + weights + optimizer
    peak = static + max(codec_act, grads + activations)
    total = peak * ALLOCATOR_OVERHEAD + CUDA_CONTEXT_GB

    return {
        "uses_gpu": uses_gpu,
        "gpus": [gpus[i] for i in gpu_indices] if uses_gpu else [],
        "estimate_gb": round(total, 2),
        "params": params,
        "breakdown": {
            "static_gb": round(static, 2),
            "codec_gb": round(codec_act, 2),
            "model_step_gb": round(grads + activations, 2),
        },
    }

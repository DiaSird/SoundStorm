import pytest
import torch

from models.decoding import num_still_masked, select_remask, steps_per_level
from models.masking import sample_training_mask
from models.rotary import RotaryEmbedding
from models.soundstorm import SoundStorm

Q, C = 4, 32


def small_model(conv_norm="layer_norm"):
    torch.manual_seed(0)
    return SoundStorm(
        Q,
        C,
        C,
        dim=32,
        depth=2,
        num_heads=4,
        ff_dim=64,
        kernel_size=5,
        conv_norm=conv_norm,
    )


def test_rope_depends_only_on_relative_offset():
    rope = RotaryEmbedding(8)
    q = torch.randn(1, 1, 1, 8).expand(1, 1, 10, 8)
    k = torch.randn(1, 1, 1, 8).expand(1, 1, 10, 8)
    scores = rope(q) @ rope(k).transpose(-2, -1)  # (1, 1, 10, 10)
    # Same offset m - n -> same score.
    assert torch.allclose(scores[0, 0, 2, 0], scores[0, 0, 7, 5], atol=1e-5)
    assert torch.allclose(scores[0, 0, 0, 3], scores[0, 0, 4, 7], atol=1e-5)


@pytest.mark.parametrize("ensure", [False, True])
def test_masking_invariants(ensure):
    B, T = 64, 20
    acoustic = torch.randint(0, C, (B, T, Q))
    padding = torch.ones(B, T, dtype=torch.bool)
    padding[0, 15:] = False
    g = torch.Generator().manual_seed(0)
    out = sample_training_mask(
        acoustic, padding, mask_id=C, ensure_masked_token=ensure, generator=g
    )
    is_masked = out.inputs == C
    for b in range(B):
        q = int(out.levels[b])
        masked_frames = is_masked[b].any(dim=1)
        # Coarser levels are never masked.
        assert not is_masked[b, :, :q].any()
        # Loss positions are exactly the masked frames of level q.
        assert torch.equal(out.loss_mask[b], is_masked[b, :, q])
        # Padding is never masked.
        assert not masked_frames[~padding[b]].any()
        if masked_frames.any():
            first = int(masked_frames.nonzero()[0])
            # Prompt frames (before the first masked frame) are untouched.
            assert torch.equal(out.inputs[b, :first], acoustic[b, :first])
        if ensure:
            assert out.loss_mask[b].any()
    # Finer levels are fully masked after the prompt: if level q is masked at
    # frame t, all levels > q are masked at t too.
    for b in range(B):
        q = int(out.levels[b])
        cur = is_masked[b, :, q]
        assert is_masked[b, cur, q:].all()


def test_padding_does_not_change_valid_outputs():
    model = small_model("layer_norm").eval()
    sem = torch.randint(0, C, (1, 10))
    ac = torch.randint(0, C, (1, 10, Q))
    short = model(sem, ac)
    pad_sem = torch.cat([sem, torch.randint(0, C, (1, 6))], dim=1)
    pad_ac = torch.cat([ac, torch.randint(0, C, (1, 6, Q))], dim=1)
    mask = torch.arange(16)[None] < 10
    padded = model(pad_sem, pad_ac, mask)
    assert torch.allclose(short, padded[:, :10], atol=1e-5)


def test_schedule_reaches_zero_and_always_progresses():
    total = torch.tensor([100])
    current = total.clone()
    for step in range(16):
        nxt = num_still_masked(total, current, step, 16)
        assert nxt < current
        current = nxt
    assert current.item() == 0


def test_select_remask_picks_least_confident():
    conf = torch.tensor([[0.9, 0.1, 0.5, 0.2]])
    masked = torch.tensor([[True, True, True, False]])
    keep = select_remask(conf, masked, torch.tensor([2]))
    assert keep.tolist() == [[False, True, True, False]]


@pytest.mark.parametrize("conv_norm", ["batch_norm", "layer_norm"])
def test_generate_fills_all_tokens_and_keeps_prompt(conv_norm):
    model = small_model(conv_norm).eval()
    sem = torch.randint(0, C, (2, 12))
    prompt = torch.randint(0, C, (2, 3, Q))
    out = model.generate(sem, prompt, steps_per_level(Q, 4, 1), temperature=1.0)
    assert out.shape == (2, 12, Q)
    assert (out != model.mask_id).all()
    assert torch.equal(out[:, :3], prompt)


def test_attention_matches_explicit_softmax():
    """SDPA gives the same result as softmax(QK^T / sqrt(d)) V with padded keys removed."""
    import math

    from models.attention import MultiHeadSelfAttention

    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(dim=32, num_heads=4).eval()
    x = torch.randn(2, 7, 32)
    mask = torch.tensor([[True] * 7, [True] * 4 + [False] * 3])
    out = attn(x, mask)

    q, k, v = attn.qkv_proj(x).chunk(3, dim=-1)
    q, k, v = (attn.split_heads(t) for t in (q, k, v))
    q, k = attn.rotary(q), attn.rotary(k)
    scores = q @ k.transpose(-2, -1) / math.sqrt(attn.head_dim)
    scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
    ref = attn.out_proj(attn.merge_heads(scores.softmax(-1) @ v))
    assert torch.allclose(out, ref, atol=1e-5)

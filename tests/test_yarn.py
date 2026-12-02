"""Tests for the YaRN context-extension module (models/yarn.py).

All CPU-only, no network. torch import-gated (agent.md).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="YaRN tests require torch")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from modern_llm.config.model_config import ModernLLMConfig  # noqa: E402
from modern_llm.models.attention import MultiHeadAttention  # noqa: E402
from modern_llm.models.transformer import ModernDecoderLM  # noqa: E402
from modern_llm.models.yarn import (  # noqa: E402
    apply_yarn,
    compute_yarn_inv_freq,
    find_correction_dim,
    yarn_temperature,
)

TINY_CONFIG_KWARGS = dict(
    vocab_size=64,
    d_model=16,
    n_layers=2,
    n_heads=2,
    ffn_hidden_size=32,
    max_seq_len=32,
    use_attention_sinks=False,
    residual_init_scale=False,
)


# --------------------------------------------------------------------------
# frequency math (pure functions)

def test_find_correction_dim_monotone():
    base, dim, max_pos = 10000.0, 64, 2048
    d_fast = find_correction_dim(32.0, dim, base, max_pos)
    d_slow = find_correction_dim(1.0, dim, base, max_pos)
    # Fewer rotations -> longer wavelength -> larger dimension index.
    assert d_slow > d_fast >= 0


def test_compute_yarn_inv_freq_boundaries():
    # Realistic geometry (head_dim=64, L=2048, base=10k): correction dims are
    # low=floor(...) ~= 8 (beta_fast=32) and high=ceil(...) ~= 21 (beta_slow=1),
    # so dims < 8 are untouched and dims > 21 are interpolated by exactly 1/s.
    # (A tiny head_dim/L like the 16/512 smoke config puts ALL dims on the
    # ramp — correct YaRN behaviour, asserted separately below.)
    head_dim, base, s, L = 64, 10000.0, 4.0, 2048
    yarn = compute_yarn_inv_freq(head_dim, base, s, L)
    plain = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    assert yarn.shape == (head_dim // 2,)

    # Highest-frequency dims (wavelength << trained context) untouched.
    assert torch.allclose(yarn[:8], plain[:8])
    # Lowest-frequency dims interpolated by exactly 1/s.
    assert torch.allclose(yarn[22:], plain[22:] / s)
    # Middle band blends monotonically from 1 down to 1/s.
    ratios = yarn / plain
    assert ratios[0] == pytest.approx(1.0)
    assert ratios[-1] == pytest.approx(1 / s)
    assert ((ratios >= 1 / s) & (ratios <= 1.0)).all()
    assert (ratios[1:8] == 1.0).all()
    assert torch.allclose(ratios[22:], torch.full_like(ratios[22:], 1 / s))


def test_compute_yarn_inv_freq_tiny_geometry_ramps_everything():
    # head_dim=16, L=512: beta_fast correction dim = floor(...) = 0, so every
    # dim is at least partially ramped (frequencies never left untouched) and
    # the lowest dims still converge to the full 1/s interpolation.
    head_dim, base, s, L = 16, 10000.0, 4.0, 512
    yarn = compute_yarn_inv_freq(head_dim, base, s, L)
    plain = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ratios = yarn / plain
    assert ratios[0] == pytest.approx(1.0)  # dim 0 sits exactly at the ramp start
    assert ratios[-1] == pytest.approx(1 / s)
    assert ((ratios >= 1 / s) & (ratios <= 1.0)).all()


def test_compute_yarn_inv_freq_identity_at_s1():
    head_dim, base = 16, 10000.0
    yarn = compute_yarn_inv_freq(head_dim, base, 1.0, 512)
    plain = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    assert torch.allclose(yarn, plain)


def test_compute_yarn_inv_freq_rejects_invalid():
    with pytest.raises(ValueError):
        compute_yarn_inv_freq(16, 10000.0, 0.5, 512)
    with pytest.raises(ValueError):
        compute_yarn_inv_freq(15, 10000.0, 2.0, 512)


def test_yarn_temperature():
    assert yarn_temperature(1.0) == 1.0
    s = math.e
    assert yarn_temperature(s) == pytest.approx(0.1 + 1.0)


# --------------------------------------------------------------------------
# apply_yarn on a tiny model

def test_apply_yarn_patches_modules_and_scale():
    model = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    attn_modules = [m for m in model.modules() if isinstance(m, MultiHeadAttention)]
    assert attn_modules
    scales_before = [m.scale for m in attn_modules]

    report = apply_yarn(model, scaling_factor=4.0)

    assert report.patched_attention_modules == len(attn_modules)
    assert report.extended_max_position == 32 * 4
    assert model.config.max_seq_len == 32 * 4
    t = yarn_temperature(4.0)
    for m, s_before in zip(attn_modules, scales_before):
        assert m.scale == pytest.approx(s_before / t)
        assert getattr(m, "_yarn_applied") is True
        # Instance patch installed: the getter returns the YaRN frequencies.
        assert torch.allclose(
            m._get_inv_freq(torch.device("cpu")),
            getattr(m, "_yarn_inv_freq"),
        )


def test_apply_yarn_forward_runs_at_extended_length():
    model = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    apply_yarn(model, scaling_factor=4.0)
    ids = torch.randint(0, 64, (1, 128))  # 4x the original max_seq_len
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
    assert out["logits"].shape == (1, 128, 64)
    assert torch.isfinite(out["logits"]).all()


def test_apply_yarn_s1_is_identity():
    model = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    attn_modules = [m for m in model.modules() if isinstance(m, MultiHeadAttention)]
    freq_before = [m._get_inv_freq(torch.device("cpu")).clone() for m in attn_modules]
    scales_before = [m.scale for m in attn_modules]

    apply_yarn(model, scaling_factor=1.0)

    for m, f, s in zip(attn_modules, freq_before, scales_before):
        assert torch.allclose(m._get_inv_freq(torch.device("cpu")), f)
        assert m.scale == pytest.approx(s)


def test_apply_yarn_twice_raises():
    model = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    apply_yarn(model, scaling_factor=2.0)
    with pytest.raises(ValueError, match="already applied"):
        apply_yarn(model, scaling_factor=2.0)


def test_apply_yarn_rejects_s_below_one():
    model = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    with pytest.raises(ValueError):
        apply_yarn(model, scaling_factor=0.5)

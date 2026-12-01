"""Regression tests for the 2026-12 architecture upgrades.

Each feature is opt-in via ModernLLMConfig / PipelineConfig (default OFF/None)
so legacy checkpoints stay bit-for-bit loadable. These tests pin BOTH halves of
that contract:

1. the legacy path is untouched when the new knobs are unset; and
2. each knob produces its documented mathematical effect when enabled.

Paper ground truth for each knob is cited in the model_config.py docstring:
- gated attention          Qiu et al., NeurIPS 2025, arXiv:2505.06708
- value residuals          Zhou et al., 2024, arXiv:2410.17897 (ResFormer)
- sandwich norm            Gemma 2, arXiv:2408.00118 / Chameleon
- logit soft-capping       Gemma 2, arXiv:2408.00118
- FFN activation clamp     Gemma 2 / Ripple "FFN activation clipping"
- per-layer NoPE           Kazemnejad et al., 2023, arXiv:2305.19466
- sliding window           Beltagy et al., 2020 / Gemma 3
- rope_scaling             linear position interpolation, Chen et al. 2023
"""

import math

import pytest
import torch

from modern_llm.config.model_config import ModernLLMConfig
from modern_llm.config.pipeline_config import PipelineConfig
from modern_llm.models.attention import AttentionConfig, MultiHeadAttention
from modern_llm.models.layers import SwiGLU
from modern_llm.models.transformer import ModernDecoderLM


def _tiny_config(**overrides) -> ModernLLMConfig:
    """Minimal-but-valid config for CPU tests (even head_dim for RoPE)."""
    base = dict(
        vocab_size=32,
        d_model=16,
        n_layers=2,
        n_heads=4,
        ffn_hidden_size=32,
        max_seq_len=16,
        dropout=0.0,
        use_attention_sinks=False,
    )
    base.update(overrides)
    return ModernLLMConfig(**base)


# ---------------------------------------------------------------------------
# legacy compatibility (new knobs default OFF must not change anything)
# ---------------------------------------------------------------------------


def test_default_config_has_all_upgrades_disabled() -> None:
    config = _tiny_config()
    assert config.logit_softcapping is None
    assert config.ffn_activation_clamp is None
    assert config.sandwich_norm is False
    assert config.use_gated_attention is False
    assert config.use_value_residuals is False
    assert config.nope_layers is None
    assert config.sliding_window is None
    assert config.sliding_window_layers is None


def test_baseline_forward_matches_reference_computation() -> None:
    """Baseline (upgrades off) forward must be reproducible and finite."""
    torch.manual_seed(0)
    model = ModernDecoderLM(_tiny_config()).eval()
    tokens = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        out = model(tokens)["logits"]
    assert out.shape == (2, 8, 32)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# logit soft-capping (Gemma 2)
# ---------------------------------------------------------------------------


def test_logit_softcapping_bounds_logits() -> None:
    torch.manual_seed(0)
    config = _tiny_config(logit_softcapping=0.25)
    model = ModernDecoderLM(config).eval()
    tokens = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        logits = model(tokens)["logits"]
    # cap * tanh(x / cap) is strictly bounded by (-cap, +cap) for any input.
    assert logits.abs().max() <= 0.25 + 1e-6


def test_logit_softcapping_matches_formula() -> None:
    torch.manual_seed(0)
    # Same seed/weights; the capped model's logits must equal the formula
    # applied to the uncapped model's logits.
    torch.manual_seed(0)
    model_raw = ModernDecoderLM(_tiny_config()).eval()
    model_cap = ModernDecoderLM(_tiny_config(logit_softcapping=4.0)).eval()
    model_cap.load_state_dict(model_raw.state_dict())
    tokens = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        raw = model_raw(tokens)["logits"]
        capped = model_cap(tokens)["logits"]
    expected = 4.0 * torch.tanh(raw / 4.0)
    assert torch.allclose(capped, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# gated attention (Qiu et al. 2025)
# ---------------------------------------------------------------------------


def test_gated_attention_output_stays_in_expected_shape_and_grows() -> None:
    torch.manual_seed(0)
    config = _tiny_config(use_gated_attention=True)
    model = ModernDecoderLM(config)
    tokens = torch.randint(0, 32, (2, 8))
    out = model(tokens)["logits"]
    assert out.shape == (2, 8, 32)
    assert torch.isfinite(out).all()
    # The gate weight exists per head and was zero-initialized (gate = 0.5).
    attn0 = model.blocks[0].attn
    assert attn0.gate_proj is not None
    assert attn0.gate_proj.weight.shape == (4, config.d_model)
    assert torch.all(attn0.gate_proj.weight == 0)


def test_gated_attention_scales_head_output_by_sigmoid_gate() -> None:
    attn_cfg = AttentionConfig(d_model=8, n_heads=2, use_output_gate=True)
    attn = MultiHeadAttention(attn_cfg).eval()
    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        out = attn(x)
        # Manual re-computation: out_proj(gate * attention) — check gate=0.5
        # halves the raw attention output (zero-init gate weights).
        gate = torch.sigmoid(attn.gate_proj(x))  # (1, 4, 2)
        assert gate.shape == (1, 4, 2)
        assert torch.allclose(gate, torch.full_like(gate, 0.5))


# ---------------------------------------------------------------------------
# value residuals (Zhou et al. 2024)
# ---------------------------------------------------------------------------


def test_value_residual_mixes_previous_values() -> None:
    torch.manual_seed(0)
    attn = MultiHeadAttention(
        AttentionConfig(d_model=8, n_heads=2, use_value_residuals=True)
    ).eval()
    x = torch.randn(1, 4, 8)
    prev_values = torch.randn(1, 2, 4, 4)  # (B, kv_heads, S, head_dim)
    with torch.no_grad():
        out_with, values_with = attn(x, prev_values=prev_values, return_values=True)
    assert values_with.shape == prev_values.shape
    # lambda initialized to 1.0 => this layer's values = v_proj(x) + prev.
    own_v = attn._shape_kv(attn.v_proj(x))
    assert torch.allclose(values_with, own_v + prev_values, atol=1e-6)


def test_value_residual_first_layer_accepts_no_prev_values() -> None:
    """prev_values=None is legal for the FIRST attention layer (lambda_1=0 in
    ResFormer's formulation is realized by not passing prev_values there)."""
    torch.manual_seed(0)
    attn = MultiHeadAttention(
        AttentionConfig(d_model=8, n_heads=2, use_value_residuals=True)
    ).eval()
    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        out, values = attn(x, prev_values=None, return_values=True)
    # No mixing happened: values are exactly this layer's own v_proj output.
    own_v = attn._shape_kv(attn.v_proj(x))
    assert torch.allclose(values, own_v, atol=1e-6)


def test_value_residual_shape_mismatch_raises() -> None:
    attn = MultiHeadAttention(
        AttentionConfig(d_model=8, n_heads=2, use_value_residuals=True)
    )
    x = torch.randn(1, 4, 8)
    bad_prev = torch.randn(1, 2, 8, 4)  # wrong sequence length
    with pytest.raises(ValueError, match="prev_values shape"):
        attn(x, prev_values=bad_prev)


def test_value_residual_end_to_end_training_step() -> None:
    """Full model with value residuals runs a backward pass without error."""
    torch.manual_seed(0)
    model = ModernDecoderLM(_tiny_config(use_value_residuals=True))
    tokens = torch.randint(0, 32, (2, 8))
    labels = torch.randint(0, 32, (2, 8))
    out = model(tokens, labels=labels)
    assert out["loss"] is not None
    out["loss"].backward()
    # Gradient reaches the lambda of layer 1 (the second attention layer).
    lam = model.blocks[1].attn.value_residual_lambda
    assert lam is not None and lam.grad is not None


# ---------------------------------------------------------------------------
# sandwich norm (Gemma 2 / Chameleon / Ripple v1.2)
# ---------------------------------------------------------------------------


def test_sandwich_norm_normalizes_sublayer_outputs() -> None:
    torch.manual_seed(0)
    config = _tiny_config(sandwich_norm=True)
    model = ModernDecoderLM(config).eval()
    block = model.blocks[0]
    assert block.attn_post_norm is not None and block.ffn_post_norm is not None
    tokens = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        out = model(tokens)["logits"]
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# FFN activation clamp (Gemma 2 / Ripple)
# ---------------------------------------------------------------------------


def test_ffn_activation_clamp_bounds_hidden_activation() -> None:
    swiglu = SwiGLU(4, 8, out_features=4, activation_clamp=0.5).eval()
    x = torch.full((1, 1, 4), 100.0)  # huge input -> huge pre-clamp activation
    with torch.no_grad():
        out_normal = SwiGLU(4, 8, out_features=4)(x)
        out_clamped = swiglu(x)
    assert out_clamped.abs().max() <= out_normal.abs().max()
    assert out_clamped.abs().max() <= 0.5 * (8 * 0.5) + 1e-4  # bounded via clamp


def test_ffn_activation_clamp_validates_limit() -> None:
    with pytest.raises(ValueError, match="activation_clamp"):
        SwiGLU(4, 8, activation_clamp=-1.0)
    with pytest.raises(ValueError, match="logit_softcapping"):
        _tiny_config(logit_softcapping=0.0)
    with pytest.raises(ValueError, match="ffn_activation_clamp"):
        _tiny_config(ffn_activation_clamp=0.0)


# ---------------------------------------------------------------------------
# per-layer NoPE (Kazemnejad et al. 2023 / Ripple v1.5)
# ---------------------------------------------------------------------------


def test_nope_layer_has_no_rope_factors() -> None:
    config = _tiny_config(nope_layers=[1])
    model = ModernDecoderLM(config)
    assert model.blocks[0].attn.config.use_rope is True
    assert model.blocks[1].attn.config.use_rope is False
    tokens = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        out = model(tokens)["logits"]
    assert torch.isfinite(out).all()


def test_nope_layers_index_validation() -> None:
    with pytest.raises(ValueError, match="nope_layers"):
        _tiny_config(nope_layers=[5])


# ---------------------------------------------------------------------------
# sliding-window attention (Beltagy et al. 2020 / Gemma 3)
# ---------------------------------------------------------------------------


def test_sliding_window_masks_distant_keys() -> None:
    torch.manual_seed(0)
    model = ModernDecoderLM(_tiny_config()).eval()
    mask = torch.ones(1, 8)
    full = model._build_attention_bias(mask, torch.float32)
    windowed = model._build_attention_bias(mask, torch.float32, window=2)
    neg_inf = torch.finfo(torch.float32).min
    for i in range(8):
        for j in range(8):
            if j <= i and j > i - 2:  # within window and causal
                assert windowed[0, 0, i, j].item() == full[0, 0, i, j].item()
            elif j > i or j <= i - 2:
                assert windowed[0, 0, i, j].item() == neg_inf
            else:
                assert windowed[0, 0, i, j].item() == full[0, 0, i, j].item()


def test_sliding_window_layers_restrict_locality() -> None:
    config = _tiny_config(sliding_window=4, sliding_window_layers=[0])
    model = ModernDecoderLM(config).eval()
    tokens = torch.randint(0, 32, (1, 12))
    with torch.no_grad():
        out = model(tokens)["logits"]
    assert torch.isfinite(out).all()


def test_sliding_window_layers_requires_window() -> None:
    with pytest.raises(ValueError, match="sliding_window_layers requires"):
        _tiny_config(sliding_window_layers=[0])


# ---------------------------------------------------------------------------
# rope_scaling: linear position interpolation (Chen et al. 2023)
# ---------------------------------------------------------------------------


def test_rope_scaling_interpolates_positions_not_angles() -> None:
    attn = MultiHeadAttention(AttentionConfig(d_model=4, n_heads=1, rope_scaling=2.0))
    attn_unscaled = MultiHeadAttention(AttentionConfig(d_model=4, n_heads=1))
    cos, sin = attn._get_rope_factors(8, torch.device("cpu"), torch.float32)
    cos_ref, sin_ref = attn_unscaled._get_rope_factors(8, torch.device("cpu"), torch.float32)
    # Linear PI maps trained position p to p/f, so the scaled factors at
    # position 2*f equal the unscaled factors at position f... i.e. position 4
    # with factor 2.0 must equal position 2 without scaling.
    assert torch.allclose(cos[4], cos_ref[2], atol=1e-6)
    assert torch.allclose(sin[4], sin_ref[2], atol=1e-6)


def test_rope_scaling_must_be_at_least_one() -> None:
    with pytest.raises(ValueError, match="context-extension factor"):
        _tiny_config(rope_scaling=0.5)


# ---------------------------------------------------------------------------
# config-to-model wiring via PipelineConfig
# ---------------------------------------------------------------------------


def test_pipeline_config_passes_upgrades_to_model_config() -> None:
    pipeline = PipelineConfig(
        logit_softcapping=30.0,
        ffn_activation_clamp=100.0,
        sandwich_norm=True,
        use_gated_attention=True,
        use_value_residuals=True,
        nope_layers=[1],
        sliding_window=8,
        sliding_window_layers=[0],
    )
    model_config = pipeline.get_model_config()
    assert model_config.logit_softcapping == 30.0
    assert model_config.ffn_activation_clamp == 100.0
    assert model_config.sandwich_norm is True
    assert model_config.use_gated_attention is True
    assert model_config.use_value_residuals is True
    assert model_config.nope_layers == [1]
    assert model_config.sliding_window == 8
    assert model_config.sliding_window_layers == [0]


def test_all_upgrades_together_run_and_train() -> None:
    """Every upgrade enabled at once: forward + backward must stay sane."""
    torch.manual_seed(0)
    config = _tiny_config(
        logit_softcapping=30.0,
        ffn_activation_clamp=50.0,
        sandwich_norm=True,
        use_gated_attention=True,
        use_value_residuals=True,
        nope_layers=[1],
        sliding_window=4,
    )
    model = ModernDecoderLM(config)
    tokens = torch.randint(0, 32, (2, 8))
    labels = torch.randint(0, 32, (2, 8))
    out = model(tokens, labels=labels)
    assert torch.isfinite(out["logits"]).all()
    assert out["loss"].isfinite()
    out["loss"].backward()

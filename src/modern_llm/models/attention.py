"""Multi-head attention primitives with research context.

- Scaled dot-product attention follows Vaswani et al. (2017, §3.2.1).
- Rotary positional embeddings (RoPE) match Su et al. (2021) using complex
  rotations to encode relative positions.
- Attention sinks extend Press et al. (2021) by prepending fixed vectors that
  every token can attend to, improving long-context stability.
- Grouped Query Attention (GQA) mirrors Ainslie et al. (2023) by sharing K/V
  heads across multiple Q heads to reduce KV cache memory.
- QK-norm (Henry et al., 2020; ViT-22B, Chameleon, OLMo-2) applies RMSNorm over
  each head's dimension to Q and K before the dot product, stabilising logits
  in bf16 at depth without changing the mathematical meaning of RoPE (RMSNorm
  is invariant to orthogonal rotations, so order w.r.t. RoPE is equivalent).

REVIEW FIX (maths): this file contained three correctness bugs that are each
explained inline at the changed site below:
  1. `_get_rope_factors` produced a repeat-interleaved cos/sin layout for BOTH
     pairing conventions. That layout is only correct for the "interleaved"
     (GPT-J style) convention. For the default "half_split" convention the
     cos/sin vectors must be `cat([freqs, freqs])` (LLaMA / GPT-NeoX style);
     with the old layout the two rotated halves received *different* rotation
     angles, so the transform was not even an orthogonal rotation and RoPE lost
     its relative-position property.
  2. When attention sinks were enabled, Q was rotated with a position offset
     of `num_attention_sinks` but K was rotated starting at position 0, so the
     same token sat at two different positions in Q vs K and every relative
     distance was wrong. Q and K must share the same offset.
  3. The SDPA / Flash-Attention path passed `attn_mask=None, is_causal=True`,
     silently dropping the additive causal+padding bias built by
     `ModernDecoderLM._build_attention_bias`. Padded key positions therefore
     leaked into the softmax on every batched forward with padding. The mask
     is now forwarded to SDPA (with `is_causal=False`, because the additive
     mask already contains the causal term).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .layers import RMSNorm


@dataclass
class AttentionConfig:
    """Hyperparameters controlling the attention mechanism.

    ARCHITECTURE UPGRADES (see ModernLLMConfig docstring in model_config.py for
    the full paper-grounded rationale): two opt-in knobs live here because they
    change what MultiHeadAttention computes, not just how blocks are wired:

    - use_output_gate: head-wise sigmoid gate on the attention output
      (Qiu et al., NeurIPS 2025 Best Paper, arXiv:2505.06708; deployed in
      Qwen3-Next and Ricursive Ripple v1.3).
    - use_value_residuals: value-residual learning across layers (Zhou et al.,
      2024, arXiv:2410.17897 "ResFormer"; Ripple v1.6).
    """

    d_model: int
    n_heads: int
    use_rope: bool = True
    rope_theta: float = 10000.0
    # Context-extension factor: positions are DIVIDED by this value (linear
    # position interpolation, Chen et al., 2023). The old semantics multiplied
    # the angles, which shrinks usable context instead of extending it.
    rope_scaling: Optional[float] = None
    rope_pairing: str = "half_split"
    use_attention_sinks: bool = False
    num_attention_sinks: int = 2
    use_gqa: bool = False
    gqa_groups: Optional[int] = None
    use_qk_norm: bool = False
    qk_norm_eps: float = 1e-5
    dropout: float = 0.0
    use_flash_attention: bool = True  # Use PyTorch SDPA (includes Flash Attention)
    # Head-wise sigmoid gate on the attention output (Qiu et al., 2025).
    use_output_gate: bool = False
    # Value-residual learning (Zhou et al., 2024). When on, forward() accepts
    # the previous attention layer's value tensor and mixes it into this
    # layer's values with a learned per-head lambda.
    use_value_residuals: bool = False

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")
        if self.n_heads <= 0:
            raise ValueError("n_heads must be positive.")
        if self.use_attention_sinks and self.num_attention_sinks <= 0:
            raise ValueError("num_attention_sinks must be > 0 when sinks are enabled.")
        if self.use_gqa:
            if not self.gqa_groups:
                raise ValueError("gqa_groups must be set when use_gqa=True.")
            if self.n_heads % self.gqa_groups != 0:
                raise ValueError("gqa_groups must divide n_heads.")


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention per Vaswani et al. (2017).

    Math:
        Attention(Q, K, V) = softmax((Q Kᵀ + mask) / sqrt(d_k)) V
        RoPE (Su et al., 2021) applies a position-dependent rotation to Q and K.

    Pre:
        - hidden_states has shape (batch, seq, d_model).
        - attention_mask is additive with shape (batch, 1, seq, seq_k).
    Post:
        - returns tensor with identical shape.
    Complexity:
        - O(seq² · d_model / n_heads) per layer due to QKᵀ.
    Invariants:
        - head_dim = d_model / n_heads (validated on init).
    """

    def __init__(self, config: AttentionConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if config.use_rope and (config.d_model // config.n_heads) % 2 != 0:
            raise ValueError("RoPE requires an even head dimension.")

        self.config = config
        self.head_dim = config.d_model // config.n_heads
        self.num_q_heads = config.n_heads
        self.num_kv_heads = config.gqa_groups if config.use_gqa and config.gqa_groups else config.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

        if config.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.qk_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.qk_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # IMPROVEMENT (gated attention, Qiu et al. 2025): one gate logit per
        # attention head, computed from the same block input. sigmoid() squashes
        # it to (0,1) and it multiplies the attention output of that head, so
        # each head learns HOW MUCH of its (sparse, query-dependent) attention
        # output to emit. The paper attributes the gain to (1) adding
        # non-linearity on top of softmax attention's low-rank map and (2)
        # query-dependent sparse modulation, which also mitigates attention
        # sinks and improves long-context extrapolation.
        # Init: zero weights => all gates start at sigmoid(0)=0.5, a symmetric
        # midpoint that neither amplifies nor suppresses heads at init, and a
        # zero init avoids the random 0.02-std weights biasing specific heads.
        self.gate_proj: Optional[nn.Linear]
        if config.use_output_gate:
            self.gate_proj = nn.Linear(config.d_model, config.n_heads, bias=False)
            nn.init.zeros_(self.gate_proj.weight)
        else:
            self.gate_proj = None
        # IMPROVEMENT (value residuals, Zhou et al. 2024): one learned lambda per
        # KV head. This layer's values become v + lambda * v_prev (ResFormer
        # dense variant). Lambda is initialized to 1.0 exactly as in the paper:
        # at init the residual fully carries the previous layer's values, and
        # gradient descent shrinks it if the shortcut is not useful. The first
        # attention layer never receives prev_values, so it is untouched.
        self.value_residual_lambda: Optional[nn.Parameter]
        if config.use_value_residuals:
            self.value_residual_lambda = nn.Parameter(torch.ones(self.num_kv_heads))
        else:
            self.value_residual_lambda = None
        # IMPROVEMENT (RoPE factor cache): cos/sin depend only on
        # (seq_len+offset, device, dtype, pairing, scaling) — none of which
        # change between steps of a fixed-length training run. Recomputing them
        # per layer per forward is pure overhead (n_layers x 2 x O(seq*head_dim)
        # elementwise ops + a seq x head_dim/2 outer product), so the factors
        # are memoized per instance. The cache is keyed on device so a model
        # moved between devices (e.g. .to('cuda') after CPU construction) cannot
        # return stale-position tensors.
        self._rope_factor_cache: dict = {}
        if config.use_attention_sinks:
            self.sink_states = nn.Parameter(
                torch.randn(config.num_attention_sinks, config.d_model) * 0.02
            )
        else:
            self.register_parameter("sink_states", None)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        prev_values: Optional[Tensor] = None,
        return_values: bool = False,
    ):
        """Attention forward.

        Args:
            hidden_states: (B, S, d_model) block input.
            attention_mask: additive causal+padding bias (B, 1, S, S_k) or None.
            prev_values: (B, num_kv_heads, S, D) values of the PREVIOUS attention
                layer, required when config.use_value_residuals is on for
                layers > 0 (ResFormer value-residual learning). May be None for
                the first layer or when the feature is off.
            return_values: when True, returns (output, values) where `values` is
                this layer's post-residual-mix values in KV-head layout
                (B, num_kv_heads, S, D), ready to be fed to the next layer as
                `prev_values`. Used by ModernDecoderLM for value-residual
                learning; False (default) keeps the plain return shape.
        """
        batch_size, seq_len, _ = hidden_states.shape
        q = self._shape_q(self.q_proj(hidden_states))
        k = self._shape_kv(self.k_proj(hidden_states))
        v = self._shape_kv(self.v_proj(hidden_states))

        # IMPROVEMENT (value residuals, Zhou et al. 2024): mix the previous
        # attention layer's values into this layer's values with a learned
        # per-head lambda BEFORE the GQA repeat and before any sink values are
        # concatenated. Doing it in KV-head space keeps the mixing aligned with
        # the v_proj output (each KV head gets its own lambda) and works for
        # both the SDPA and manual paths downstream. prev_values=None is legal
        # and means "this is the first attention layer" (lambda_1 = 0 in the
        # paper's formulation is realized by never passing prev_values there);
        # ModernDecoderLM threads the chain so every later layer receives them.
        if self.value_residual_lambda is not None and prev_values is not None:
            if prev_values.shape != v.shape:
                raise ValueError(
                    f"prev_values shape {tuple(prev_values.shape)} does not match "
                    f"this layer's values shape {tuple(v.shape)}"
                )
            # lambda broadcasts per KV head on dim 1. A bare (kv_heads,) tensor
            # would right-align against the LAST dim (head_dim) and raise a
            # broadcast error, so it is reshaped to (1, kv_heads, 1, 1).
            lambda_ = self.value_residual_lambda.to(v.dtype).view(1, -1, 1, 1)
            v = v + lambda_ * prev_values
        # Keep the post-mix values for value-residual threading (see the
        # `return_values` docstring). Snapshot BEFORE the GQA repeat / sink
        # concatenation so the next layer always receives the same layout its
        # own v_proj produces.
        v_mixed = v

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.config.use_rope:
            # FIX (review): attention sinks occupy the first
            # `num_attention_sinks` key slots, so real tokens start at position
            # `num_attention_sinks` in the key axis. Q and K must be rotated
            # with the SAME offset, otherwise token i sits at position
            # (sinks + i) in Q but position i in K and the dot product encodes
            # (i - j + sinks) instead of the pure relative distance (i - j).
            # The old code applied the offset only to Q, silently corrupting
            # every relative position whenever sinks were enabled.
            rope_offset = (
                self.config.num_attention_sinks
                if self.config.use_attention_sinks
                else 0
            )
            q = self._apply_rope(q, seq_len, offset=rope_offset)
            # FIX (review): apply the identical offset to K (previously K was
            # rotated with offset=0 — see comment above for why that breaks the
            # relative-position property of RoPE).
            k = self._apply_rope(k, seq_len, offset=rope_offset)

        if self.num_kv_heads != self.num_q_heads:
            repeat_factor = self.num_q_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        key_length = seq_len
        if self.config.use_attention_sinks and self.sink_states is not None:
            sink_states = self.sink_states.unsqueeze(0).expand(batch_size, -1, -1)
            sink_k = self._shape_kv(self.k_proj(sink_states))
            sink_v = self._shape_kv(self.v_proj(sink_states))
            if self.k_norm is not None:
                sink_k = self.k_norm(sink_k)
            if self.config.use_rope:
                # Sinks themselves occupy key positions 0..num_sinks-1, which
                # is exactly the gap the real tokens were shifted by above, so
                # offset=0 here is correct and consistent with the Q/K offset.
                sink_k = self._apply_rope(sink_k, self.config.num_attention_sinks, offset=0)
            if self.num_kv_heads != self.num_q_heads:
                repeat_factor = self.num_q_heads // self.num_kv_heads
                sink_k = sink_k.repeat_interleave(repeat_factor, dim=1)
                sink_v = sink_v.repeat_interleave(repeat_factor, dim=1)
            k = torch.cat([sink_k, k], dim=2)
            v = torch.cat([sink_v, v], dim=2)
            key_length += self.config.num_attention_sinks
            if attention_mask is not None:
                sink_bias = torch.zeros(
                    batch_size,
                    1,
                    attention_mask.size(-2),
                    self.config.num_attention_sinks,
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                )
                attention_mask = torch.cat([sink_bias, attention_mask], dim=-1)

        # Use Flash Attention (SDPA) when enabled and no attention sinks
        # SDPA is 2-4x faster and more memory efficient
        use_sdpa = (
            self.config.use_flash_attention
            and not self.config.use_attention_sinks
            and hasattr(F, "scaled_dot_product_attention")
        )

        if use_sdpa:
            # SDPA expects (B, H, S, D) format - already in this format.
            dropout_p = self.config.dropout if self.training else 0.0
            if attention_mask is not None:
                # FIX (review): forward the additive attention bias to SDPA.
                # The old code computed the SDPA call with `attn_mask=None,
                # is_causal=True` unconditionally, so the causal+padding bias
                # produced by `ModernDecoderLM._build_attention_bias` was
                # silently ignored and padded key positions contributed to the
                # softmax. `is_causal=False` is used here because the additive
                # mask already includes the causal upper-triangular term.
                # MERGE NOTE: the shape guard below was ported from
                # fix/training-correctness — SDPA would otherwise broadcast a
                # mis-shaped mask into wrong logits instead of failing fast,
                # which silently corrupts attention scores.
                if attention_mask.shape[-1] != key_length:
                    raise ValueError(
                        f"attention_mask length {attention_mask.shape[-1]} "
                        f"does not match K length {key_length}"
                    )
                context = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=attention_mask,
                    dropout_p=dropout_p,
                    is_causal=False,
                    scale=self.scale,
                )
            else:
                # No explicit mask: the plain causal flag is both correct and
                # the fastest path (it lets SDPA use its fused causal kernel).
                context = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,
                    dropout_p=dropout_p,
                    is_causal=True,
                    scale=self.scale,
                )
            # Reshape from (B, H, S, D) to (B, S, d_model)
            context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.config.d_model)
            output = self._apply_output_gate(context, hidden_states)
            if return_values:
                return output, v_mixed
            return output
        else:
            # Fallback to manual attention (needed for attention sinks)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if attention_mask is not None:
                if attention_mask.shape[-1] != key_length:
                    raise ValueError(
                        f"attention_mask length {attention_mask.shape[-1]} "
                        f"does not match K length {key_length}"
                    )
                attn_scores = attn_scores + attention_mask

            attn_probs = torch.softmax(attn_scores, dim=-1, dtype=torch.float32).to(attn_scores.dtype)
            attn_probs = self.dropout(attn_probs)
            context = torch.matmul(attn_probs, v)
            context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.config.d_model)
            # IMPROVEMENT (gated attention): the gate is applied identically on
            # the manual path so behaviour is path-independent.
            output = self._apply_output_gate(context, hidden_states)
            if return_values:
                return output, v_mixed
            return output

    # --- helpers -----------------------------------------------------------------

    def _apply_output_gate(self, context: Tensor, block_input: Tensor) -> Tensor:
        """Apply the head-wise sigmoid output gate (Qiu et al., 2025) when enabled.

        Math:
            out_h = sigmoid(g_h(x)) * attn_out_h
        where g is a learned d_model -> n_heads map over the block input and
        the gate is broadcast over the head dimension. Returns context
        unchanged when use_output_gate is off (single `if` check, no cost).
        """
        if self.gate_proj is None:
            return context
        # context: (B, S, d_model) — split back to heads to apply the scalar
        # gate per head, matching the paper's "head-specific sigmoid gate after
        # SDPA". gate stays in (B, S, n_heads) layout and is expanded to
        # (B, S, n_heads, 1) so it broadcasts along head_dim in the SAME dim
        # order as context (a transpose here would pair the gate with the wrong
        # axis and fail broadcasting).
        gate = torch.sigmoid(self.gate_proj(block_input)).unsqueeze(-1)  # (B, S, n_heads, 1)
        context = context.view(
            context.size(0), context.size(1), self.num_q_heads, self.head_dim
        )
        context = context * gate.to(context.dtype)
        return context.reshape(context.size(0), context.size(1), self.config.d_model)

    def _shape_q(self, tensor: Tensor) -> Tensor:
        batch_size, seq_len, _ = tensor.shape
        return tensor.view(batch_size, seq_len, self.num_q_heads, self.head_dim).transpose(1, 2)

    def _shape_kv(self, tensor: Tensor) -> Tensor:
        batch_size, seq_len, _ = tensor.shape
        return tensor.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

    def _apply_rope(self, tensor: Tensor, seq_len: int, offset: int = 0) -> Tensor:
        cos, sin = self._get_rope_factors(seq_len + offset, tensor.device, tensor.dtype)
        cos = cos[offset : offset + seq_len]
        sin = sin[offset : offset + seq_len]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        return (tensor * cos) + (self._rotate_half(tensor) * sin)

    def _get_rope_factors(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        inv_freq = self._get_inv_freq(device)
        freqs = torch.outer(
            torch.arange(seq_len, device=device), inv_freq
        )
        if self.config.rope_scaling:
            # IMPROVEMENT (rope_scaling semantics, linear position interpolation
            # — Chen et al., 2023, arXiv:2306.15595): a context-extension factor
            # f means the model trained at max_seq_len should now handle
            # max_seq_len * f positions, which is achieved by DIVIDING the
            # trained positions by f (interpolating) so every angle stays inside
            # the trained range. The previous code MULTIPLIED the angles by f:
            # that spins RoPE faster, pushes angles past anything seen in
            # training and SHRINKS usable context — the exact inverse of the
            # documented intent, and it made the flag unusable in practice.
            freqs = freqs / self.config.rope_scaling
        # IMPROVEMENT (RoPE factor cache): memoize cos/sin per
        # (seq_len, device, dtype). Cache growth is bounded: a training run uses
        # a handful of lengths (train seq, eval seq), so eviction is not needed.
        cache_key = (seq_len, str(device), dtype)
        cached = self._rope_factor_cache.get(cache_key)
        if cached is not None:
            return cached
        # MERGE NOTE: both review branches fixed the same cos/sin-layout bug.
        # This version's comment records the full mathematical rationale for
        # why the layout must depend on the pairing convention.
        #
        # FIX (review): the cos/sin layout must match the rotation-pairing
        # convention used by `_rotate_half`. Previously BOTH conventions used
        # `repeat_interleave(2)`, which produces [θ0, θ0, θ1, θ1, ...].
        #
        # - "interleaved" (GPT-J style): `_rotate_half` pairs dimensions
        #   (2i, 2i+1), and both members of a pair must share angle θ_i, i.e.
        #   the layout [θ0, θ0, θ1, θ1, ...] — exactly `repeat_interleave(2)`.
        # - "half_split" (LLaMA / GPT-NeoX style, the DEFAULT here):
        #   `_rotate_half` pairs dimension i with dimension i + head_dim/2, so
        #   the cos/sin vectors must be [θ0..θ_{d/2-1}, θ0..θ_{d/2-1}], i.e.
        #   `cat([freqs, freqs])`. With the old repeat-interleaved layout the
        #   two halves of a pair received angles θ_{i//2} and
        #   θ_{(i+d/2)//2} ≠ θ_{i//2}, which is not a rotation at all: the
        #   transform stopped being orthogonal and RoPE lost its
        #   relative-position property (dot(q_i, k_j) no longer depends only
        #   on i - j). This is the bug acknowledged by the "legacy
        #   checkpoints" comment on `ModernLLMConfig.rope_pairing`.
        if self.config.rope_pairing == "interleaved":
            cos = torch.cos(freqs).repeat_interleave(2, dim=-1).to(dtype=dtype)
            sin = torch.sin(freqs).repeat_interleave(2, dim=-1).to(dtype=dtype)
        else:  # "half_split" (default)
            cos = torch.cos(freqs).repeat(1, 2).to(dtype=dtype)
            sin = torch.sin(freqs).repeat(1, 2).to(dtype=dtype)
        self._rope_factor_cache[cache_key] = (cos, sin)
        return cos, sin

    def _get_inv_freq(self, device: torch.device) -> Tensor:
        """Return a valid RoPE frequency buffer, repairing HF meta-load damage."""

        inv_freq = getattr(self, "inv_freq", None)
        expected = self.head_dim // 2
        expected_inv_freq = 1.0 / (
            self.config.rope_theta
            ** (torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim)
        )
        if (
            not isinstance(inv_freq, Tensor)
            or inv_freq.numel() != expected
            or inv_freq.device.type == "meta"
            or not torch.isfinite(inv_freq.detach().float()).all()
            or not torch.allclose(
                inv_freq.to(device=device).detach().float(),
                expected_inv_freq,
                rtol=1e-5,
                atol=1e-7,
            )
        ):
            self.register_buffer("inv_freq", expected_inv_freq, persistent=False)
            return expected_inv_freq
        return inv_freq.to(device=device)

    def _rotate_half(self, x: Tensor) -> Tensor:
        if self.config.rope_pairing == "interleaved":
            x_even = x[..., ::2]
            x_odd = x[..., 1::2]
            return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
        x1, x2 = x[..., : x.size(-1) // 2], x[..., x.size(-1) // 2 :]
        return torch.cat([-x2, x1], dim=-1)

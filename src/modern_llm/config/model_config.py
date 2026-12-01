"""Model configuration dataclasses with strict validation.

The fields mirror decoder-only LMs such as GPT (Radford et al., 2018) and
LLaMA (Touvron et al., 2023), capturing architectural toggles (RoPE, RMSNorm,
SwiGLU, GQA, MoE) discussed in those papers.

ARCHITECTURE UPGRADES (2026-12): a set of opt-in modernization knobs was added,
each grounded in a specific recent paper/production model and each DEFAULT OFF
so existing checkpoints and regression tests keep loading bit-for-bit:

- logit_softcapping            Gemma 2 (Gemma Team, 2024, arXiv:2408.00118,
                               \u00a73.2): final-layer logits squashed with
                               cap*tanh(logits/cap) to bound their magnitude in
                               bf16 and soften the softmax distribution.
- ffn_activation_clamp         Gemma 2 clamps intermediate activations; also
                               listed as "FFN activation clipping" in
                               Ricursive Ripple's model report. Hard-clamps the
                               SwiGLU hidden activation to \u00b1limit to stop
                               activation-spike blowups at depth.
- sandwich_norm                Gemma 2 / Chameleon style pre+post norm (Ripple
                               v1.2 switched from post-norm to pre+post norm):
                               an extra RMSNorm is applied to the sublayer OUTPUT
                               before the residual add, bounding the residual
                               stream growth that pure pre-norm allows.
- use_gated_attention          Head-wise sigmoid gate on the attention output
                               (Qiu et al., NeurIPS 2025 Best Paper,
                               arXiv:2505.06708; used in Qwen3-Next and Ripple
                               v1.3): consistently improves loss + long-context
                               extrapolation and mitigates attention sinks.
- use_value_residuals          Value-residual learning (Zhou et al., 2024,
                               arXiv:2410.17897 / ACL 2025 "ResFormer"; Ripple
                               v1.6): each attention layer mixes its values with
                               the PREVIOUS layer's values via a learned per-head
                               \u03bb, mitigating attention concentration at depth.
- nope_layers                  Per-layer RoPE removal (NoPE: Kazemnejad et al.,
                               2023, arXiv:2305.19466; Ripple v1.5 "global
                               NoPE"): causal masking alone can encode position;
                               dropping RoPE on selected layers often helps.
- sliding_window(_layers)      Sliding-window attention for local layers
                               (Longformer: Beltagy et al., 2020; Gemma 3 local
                               : global interleave; Ripple "reduced SWA window
                               size + increased SWA ratio"): cuts attention
                               memory from O(L\u00b2) to O(L\u00b7W) on local layers.
- rope_scaling (fixed)         Linear position interpolation (Chen et al.,
                               2023, arXiv:2306.15595): positions are DIVIDED by
                               the factor for context extension. The previous
                               implementation MULTIPLIED the rotation angles,
                               which compresses context instead of extending it
                               \u2014 exactly backwards (see the inline comment).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class MoEConfig:
    """Configuration for a Mixture-of-Experts feedforward sub-layer."""

    num_experts: int = 4
    top_k: int = 2
    dropout: float = 0.0
    capacity_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, received {self.num_experts}")
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(
                f"top_k must be in [1, num_experts], received top_k={self.top_k}, num_experts={self.num_experts}"
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), received {self.dropout}")
        if self.capacity_factor < 1.0:
            raise ValueError(f"capacity_factor must be >= 1.0, received {self.capacity_factor}")


@dataclass
class ModernLLMConfig:
    """Configuration for the custom decoder-only Transformer."""

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    ffn_hidden_size: int
    max_seq_len: int
    rmsnorm_eps: float = 1e-5
    dropout: float = 0.0
    initializer_range: float = 0.02
    rope_theta: float = 10000.0
    # Context-extension factor for RoPE linear position interpolation (Chen et
    # al., 2023, arXiv:2306.15595). A factor f>1 means "the model was trained
    # at max_seq_len and should now see max_seq_len*f positions": trained
    # positions p are mapped to p/f so the rotation angles stay in-distribution
    # at longer context. NOTE the previous implementation MULTIPLIED the angles
    # by f, which SPINS RoPE faster and SHRINKS usable context — the opposite
    # of the documented intent. (No shipped config used the old flag, so the
    # semantics could be corrected without breaking any checkpoint.)
    rope_scaling: Optional[float] = None
    # Legacy checkpoints used half-split rotation with interleaved cos/sin
    # factors. New training configs should set this to "interleaved", which is
    # the standard RoPE pairing for repeat-interleaved factors.
    rope_pairing: str = "half_split"
    use_rope: bool = True
    use_attention_sinks: bool = True
    num_attention_sinks: int = 2
    use_swiglu: bool = True
    swiglu_multiplier: float = 2.0
    use_gqa: bool = False
    gqa_groups: Optional[int] = None
    use_qk_norm: bool = False
    use_moe: bool = False
    moe_config: Optional[MoEConfig] = None
    tie_embeddings: bool = True
    scale_embeddings: bool = False
    residual_init_scale: bool = True
    z_loss_coef: float = 0.0
    # --- architecture-upgrade knobs (all default OFF; see module docstring) ---
    # Gemma 2 final-logit soft-capping. None = disabled (raw logits preserved).
    logit_softcapping: Optional[float] = None
    # Hard clamp \u00b1limit on the SwiGLU hidden activation. None = disabled.
    ffn_activation_clamp: Optional[float] = None
    # Pre+post (sandwich) RMSNorm: normalize sublayer outputs before residual add.
    sandwich_norm: bool = False
    # Head-wise sigmoid gate on attention output (Qiu et al., 2025).
    use_gated_attention: bool = False
    # Value-residual learning across attention layers (Zhou et al., 2024).
    use_value_residuals: bool = False
    # Layer indices on which RoPE is dropped entirely (NoPE; must be < n_layers).
    nope_layers: Optional[List[int]] = None
    # Sliding-window size for local-attention layers (None = full attention).
    sliding_window: Optional[int] = None
    # Which layers use the sliding window. None + sliding_window set = ALL
    # attention layers become local; an explicit list restricts it per layer.
    sliding_window_layers: Optional[List[int]] = None
    sequence_mixer: str = "attention"
    gated_deltanet_layers: Optional[List[int]] = None
    gated_deltanet_num_heads: Optional[int] = None
    gated_deltanet_conv_kernel: int = 4
    lfm2_attention_layers: Optional[List[int]] = None
    lfm2_conv_kernel: int = 3
    lfm2_conv_bias: bool = False
    use_matformer: bool = False
    matformer_granularities: Optional[List[int]] = None
    matformer_train_sample: bool = False
    matformer_sampling_probs: Optional[List[float]] = None
    matformer_active_granularity: Optional[int] = None

    def __post_init__(self) -> None:
        self._validate_dimensions()
        self._validate_attention_settings()
        self._validate_moe_settings()
        self._validate_sequence_mixer_settings()
        self._validate_matformer_settings()
        # Validate the new architecture-upgrade knobs together so a single bad
        # value is reported once, close to where it is set.
        self._validate_arch_upgrade_settings()

    def _validate_dimensions(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, received {self.vocab_size}")
        if self.d_model <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model must be positive and divisible by n_heads "
                f"(d_model={self.d_model}, n_heads={self.n_heads})"
            )
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, received {self.n_layers}")
        if self.ffn_hidden_size <= self.d_model:
            raise ValueError(
                f"ffn_hidden_size must exceed d_model "
                f"(ffn_hidden_size={self.ffn_hidden_size}, d_model={self.d_model})"
            )
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, received {self.max_seq_len}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), received {self.dropout}")
        if self.rmsnorm_eps <= 0:
            raise ValueError(f"rmsnorm_eps must be positive, received {self.rmsnorm_eps}")
        if self.initializer_range <= 0:
            raise ValueError(f"initializer_range must be positive, received {self.initializer_range}")
        if self.z_loss_coef < 0:
            raise ValueError(f"z_loss_coef must be non-negative, received {self.z_loss_coef}")

    def _validate_attention_settings(self) -> None:
        if self.use_attention_sinks and self.num_attention_sinks <= 0:
            raise ValueError(
                f"num_attention_sinks must be positive when use_attention_sinks is True, "
                f"received {self.num_attention_sinks}"
            )
        if self.use_gqa:
            if not self.gqa_groups:
                raise ValueError("gqa_groups must be provided when use_gqa is True")
            if self.n_heads % self.gqa_groups != 0:
                raise ValueError(
                    f"gqa_groups must divide n_heads (gqa_groups={self.gqa_groups}, n_heads={self.n_heads})"
                )
        if self.rope_scaling is not None and self.rope_scaling <= 0:
            raise ValueError(f"rope_scaling must be positive, received {self.rope_scaling}")
        if self.rope_pairing not in {"half_split", "interleaved"}:
            raise ValueError(
                "rope_pairing must be one of {'half_split', 'interleaved'}, "
                f"received {self.rope_pairing!r}"
            )
        # IMPROVEMENT (rope_scaling semantics): rope_scaling is documented as a
        # CONTEXT-EXTENSION factor (linear position interpolation, Chen et al.,
        # 2023). Validating >= 1.0 rejects the nonsensical range 0<f<1, where
        # "extension" would mean compressing the sequence instead of growing
        # the usable context. The old code multiplied angles by any f>0 which
        # always SHRANK the context window for f>1; see the field comment above.
        if self.rope_scaling is not None and self.rope_scaling < 1.0:
            raise ValueError(
                f"rope_scaling is a context-extension factor and must be >= 1.0 "
                f"(linear position interpolation), received {self.rope_scaling}"
            )

    def _validate_arch_upgrade_settings(self) -> None:
        """Validate the opt-in architecture-upgrade knobs (see module docstring)."""

        # Logit soft-capping: the cap must be a positive bound for the tanh
        # squash cap*tanh(logits/cap) to be well-defined; Gemma 2 uses 30.0.
        if self.logit_softcapping is not None and self.logit_softcapping <= 0:
            raise ValueError(
                f"logit_softcapping must be positive when set, received {self.logit_softcapping}"
            )
        # FFN activation clamp: a non-positive limit would clamp every hidden
        # value to zero and kill the feedforward path entirely.
        if self.ffn_activation_clamp is not None and self.ffn_activation_clamp <= 0:
            raise ValueError(
                f"ffn_activation_clamp must be positive when set, received {self.ffn_activation_clamp}"
            )
        # NoPE layers must address real decoder blocks; reuse the shared
        # index validator so the error message matches the other layer lists.
        if self.nope_layers is not None:
            self._validate_layer_indices("nope_layers", self.nope_layers)
            # Dropping RoPE everywhere removes all positional information beyond
            # causal masking — allowed (pure NoPE) but flagged loudly so it is
            # never set accidentally.
            if len(self.nope_layers) == self.n_layers:
                print(
                    "[config] WARNING: nope_layers covers every layer; the model "
                    "is a pure NoPE transformer (position encoded only via causal "
                    "masking)."
                )
        # Sliding window: the window must be a positive number of key positions.
        if self.sliding_window is not None:
            if self.sliding_window <= 0:
                raise ValueError(
                    f"sliding_window must be positive when set, received {self.sliding_window}"
                )
            if self.sliding_window_layers is not None:
                self._validate_layer_indices(
                    "sliding_window_layers", self.sliding_window_layers
                )
        elif self.sliding_window_layers is not None:
            # A layer list without a window size is a no-op config bug; fail
            # fast instead of silently training full attention.
            raise ValueError(
                "sliding_window_layers requires sliding_window to be set"
            )

    def _validate_moe_settings(self) -> None:
        if self.use_moe and self.moe_config is None:
            raise ValueError("moe_config must be set when use_moe is True")
        if not self.use_moe and self.moe_config is not None:
            raise ValueError("moe_config should be None when use_moe is False")

    def _validate_sequence_mixer_settings(self) -> None:
        allowed = {"attention", "gated_deltanet", "hybrid_gated_deltanet", "hybrid_lfm2"}
        if self.sequence_mixer not in allowed:
            raise ValueError(
                f"sequence_mixer must be one of {sorted(allowed)}, received {self.sequence_mixer!r}"
            )
        if self.gated_deltanet_conv_kernel <= 0:
            raise ValueError(
                f"gated_deltanet_conv_kernel must be positive, received {self.gated_deltanet_conv_kernel}"
            )

        delta_heads = self.gated_deltanet_num_heads or self.n_heads
        if delta_heads <= 0 or self.d_model % delta_heads != 0:
            raise ValueError(
                f"gated_deltanet_num_heads must be positive and divide d_model "
                f"(gated_deltanet_num_heads={delta_heads}, d_model={self.d_model})"
            )

        if self.sequence_mixer == "hybrid_gated_deltanet" and self.gated_deltanet_layers is None:
            raise ValueError(
                "gated_deltanet_layers must be provided when sequence_mixer='hybrid_gated_deltanet'"
            )
        if self.gated_deltanet_layers is not None:
            self._validate_layer_indices("gated_deltanet", self.gated_deltanet_layers)

        if self.lfm2_conv_kernel <= 0:
            raise ValueError(f"lfm2_conv_kernel must be positive, received {self.lfm2_conv_kernel}")
        if self.sequence_mixer == "hybrid_lfm2":
            if not self.lfm2_attention_layers:
                raise ValueError(
                    "lfm2_attention_layers must be provided when sequence_mixer='hybrid_lfm2'"
                )
            if self.use_moe:
                raise ValueError("LFM2 dense hybrid blocks are not compatible with use_moe=True")
        if self.lfm2_attention_layers is not None:
            self._validate_layer_indices("lfm2_attention", self.lfm2_attention_layers)

    def _validate_layer_indices(self, name: str, layer_indices: List[int]) -> None:
        if len(set(layer_indices)) != len(layer_indices):
            raise ValueError(f"{name} layer indices must not contain duplicates")
        for layer_idx in layer_indices:
            if layer_idx < 0 or layer_idx >= self.n_layers:
                raise ValueError(f"{name} layer index {layer_idx} is outside [0, {self.n_layers})")

    def uses_gated_deltanet_layer(self, layer_index: int) -> bool:
        """Return whether a decoder block should use the opt-in Gated DeltaNet mixer."""

        if self.sequence_mixer == "attention":
            return False
        if self.sequence_mixer == "gated_deltanet":
            return True
        if self.sequence_mixer != "hybrid_gated_deltanet":
            return False
        return layer_index in set(self.gated_deltanet_layers or [])

    def uses_lfm2_attention_layer(self, layer_index: int) -> bool:
        """Return whether a hybrid LFM2 block should use attention instead of short conv."""

        if self.sequence_mixer != "hybrid_lfm2":
            return False
        return layer_index in set(self.lfm2_attention_layers or [])

    def _validate_matformer_settings(self) -> None:
        if not self.use_matformer:
            if self.matformer_granularities is not None:
                raise ValueError("matformer_granularities requires use_matformer=True")
            if self.matformer_train_sample:
                raise ValueError("matformer_train_sample requires use_matformer=True")
            if self.matformer_sampling_probs is not None:
                raise ValueError("matformer_sampling_probs requires use_matformer=True")
            if self.matformer_active_granularity is not None:
                raise ValueError("matformer_active_granularity requires use_matformer=True")
            return

        if self.use_moe:
            raise ValueError("MatFormer FFN slicing is not compatible with use_moe=True")
        if self.sequence_mixer == "hybrid_lfm2":
            raise ValueError("MatFormer FFN slicing is not compatible with sequence_mixer='hybrid_lfm2'")

        if self.matformer_granularities is None:
            if self.ffn_hidden_size != self.d_model * 4:
                raise ValueError(
                    "matformer_granularities must be provided unless "
                    "ffn_hidden_size is 4 * d_model"
                )
            self.matformer_granularities = [
                self.d_model // 2,
                self.d_model,
                self.d_model * 2,
                self.ffn_hidden_size,
            ]

        granularities = self.matformer_granularities
        if not granularities:
            raise ValueError("matformer_granularities must not be empty")
        previous = 0
        for granularity in granularities:
            if isinstance(granularity, bool) or not isinstance(granularity, int):
                raise ValueError("matformer_granularities must contain integers")
            if granularity <= 0:
                raise ValueError("matformer_granularities must be positive")
            if granularity <= previous:
                raise ValueError("matformer_granularities must be strictly increasing")
            previous = granularity
        if granularities[-1] != self.ffn_hidden_size:
            raise ValueError(
                "matformer_granularities must end at ffn_hidden_size "
                f"(last={granularities[-1]}, ffn_hidden_size={self.ffn_hidden_size})"
            )

        if (
            self.matformer_active_granularity is not None
            and self.matformer_active_granularity not in granularities
        ):
            raise ValueError("matformer_active_granularity must be one of matformer_granularities")

        if self.matformer_sampling_probs is None:
            return
        if len(self.matformer_sampling_probs) != len(granularities):
            raise ValueError("matformer_sampling_probs must match matformer_granularities length")
        total = 0.0
        for prob in self.matformer_sampling_probs:
            if not math.isfinite(prob) or prob < 0.0:
                raise ValueError("matformer_sampling_probs must be finite and non-negative")
            total += prob
        if total <= 0.0:
            raise ValueError("matformer_sampling_probs must have positive total mass")

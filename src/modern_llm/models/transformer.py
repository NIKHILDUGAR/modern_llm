"""Decoder-only Transformer scaffold with research-grounded commentary.

Architecture references:
- Transformer decoder stack from Vaswani et al. (2017, §3) with causal masking.
- RoPE positional encodings per Su et al. (2021) for better extrapolation.
- RMSNorm (Zhang & Sennrich, 2019) and SwiGLU (Shazeer, 2020; PaLM, 2022).
- Attention sinks inspired by Press et al. (2021) for long-context stability.

This module documents the math/architecture before Phase 1 fleshes out the code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Dict, Iterator, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from modern_llm.config.model_config import ModernLLMConfig
from modern_llm.models.attention import AttentionConfig, MultiHeadAttention
from modern_llm.models.gated_deltanet import GatedDeltaNet, GatedDeltaNetConfig
from modern_llm.models.lfm2 import LFM2MLP, LFM2ShortConv
from modern_llm.models.layers import RMSNorm, SwiGLU
from modern_llm.models.moe import MixtureOfExperts


@dataclass(frozen=True)
class QuantizableLinearRef:
    """Stable reference to a linear layer that can be quantized opt-in."""

    module_path: str
    parent: nn.Module
    attr_name: str
    module: nn.Linear
    block_index: Optional[int]
    group: str


class DecoderBlock(nn.Module):
    """Transformer decoder block (Vaswani et al., 2017).

    Math:
        h' = h + MultiHeadAttention(RMSNorm(h))
        h'' = h' + SwiGLU(RMSNorm(h'))
        where attention implements softmax(QKᵀ/√d_k) V with RoPE rotations.

    Pre:
        - hidden_states shape: (batch, seq, d_model)
        - attention_mask encodes causal + optional sink positions.
    Post:
        - returns tensor of same shape, ready for the next block.
    Complexity:
        - Dominated by attention: O(seq² * d_model / n_heads) per block.
    Invariants:
        - Residual connections keep tensor dimensionality constant.
    """

    def __init__(self, config: ModernLLMConfig, layer_index: int) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.uses_gated_deltanet = config.uses_gated_deltanet_layer(layer_index)
        self.uses_lfm2 = config.sequence_mixer == "hybrid_lfm2"
        self.uses_lfm2_attention = config.uses_lfm2_attention_layer(layer_index)
        self.uses_lfm2_short_conv = self.uses_lfm2 and not self.uses_lfm2_attention
        if self.uses_gated_deltanet:
            self.gated_deltanet = GatedDeltaNet(
                GatedDeltaNetConfig(
                    d_model=config.d_model,
                    num_heads=config.gated_deltanet_num_heads or config.n_heads,
                    conv_kernel=config.gated_deltanet_conv_kernel,
                    dropout=config.dropout,
                    rmsnorm_eps=config.rmsnorm_eps,
                )
            )
        elif self.uses_lfm2_short_conv:
            self.conv = LFM2ShortConv(
                d_model=config.d_model,
                kernel_size=config.lfm2_conv_kernel,
                bias=config.lfm2_conv_bias,
            )
        else:
            # IMPROVEMENT (per-layer NoPE, Kazemnejad et al. 2023 + Ripple v1.5):
            # layers listed in config.nope_layers drop RoPE entirely and rely on
            # causal masking for position. In ResFormer/Ripple-style stacks a
            # mix of RoPE and NoPE layers improves length generalization while
            # keeping the strong local inductive bias where RoPE is kept.
            layer_uses_rope = config.use_rope and not (
                config.nope_layers is not None
                and layer_index in config.nope_layers
            )
            attn_config = AttentionConfig(
                d_model=config.d_model,
                n_heads=config.n_heads,
                use_rope=layer_uses_rope,
                rope_theta=config.rope_theta,
                rope_scaling=config.rope_scaling,
                rope_pairing=config.rope_pairing,
                use_attention_sinks=config.use_attention_sinks,
                num_attention_sinks=config.num_attention_sinks,
                use_gqa=config.use_gqa,
                gqa_groups=config.gqa_groups,
                use_qk_norm=config.use_qk_norm,
                qk_norm_eps=config.rmsnorm_eps,
                dropout=config.dropout,
                # IMPROVEMENT: forward the new opt-in attention knobs (gated
                # attention + value residuals) so a single ModernLLMConfig
                # configures the whole stack.
                use_output_gate=config.use_gated_attention,
                use_value_residuals=config.use_value_residuals,
            )
            self.attn = MultiHeadAttention(attn_config)
        self.attn_norm = RMSNorm(config.d_model, config.rmsnorm_eps)
        self.ffn_norm = RMSNorm(config.d_model, config.rmsnorm_eps)
        # IMPROVEMENT (pre+post / "sandwich" norm, Gemma 2 & Chameleon; Ripple
        # v1.2 switched from post-norm to pre+post norm): optional extra RMSNorm
        # applied to each sublayer's OUTPUT before the residual add. Pure
        # pre-norm lets the residual stream magnitude grow unbounded with depth
        # (each sublayer adds un-normalized output); the post-norm bounds that
        # growth and measurably stabilizes training. Norms are created lazily as
        # identity-free: when sandwich_norm is off these stay None and forward
        # takes the exact legacy path, so checkpoints are unaffected.
        self.sandwich_norm = config.sandwich_norm
        if self.sandwich_norm:
            self.attn_post_norm = RMSNorm(config.d_model, config.rmsnorm_eps)
            self.ffn_post_norm = RMSNorm(config.d_model, config.rmsnorm_eps)
        else:
            self.attn_post_norm = None
            self.ffn_post_norm = None
        hidden = config.ffn_hidden_size
        if self.uses_lfm2:
            self.ffn = LFM2MLP(config.d_model, hidden)
        elif config.use_moe and config.moe_config is not None:
            self.ffn = MixtureOfExperts(config.d_model, config.moe_config)
        else:
            # IMPROVEMENT: forward the optional FFN activation clamp (Gemma 2
            # activation capping / Ripple FFN clipping) into the SwiGLU block.
            self.ffn = SwiGLU(
                config.d_model,
                hidden,
                out_features=config.d_model,
                activation_clamp=config.ffn_activation_clamp,
            )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        matformer_hidden_size: Optional[int] = None,
        prev_values: Optional[Tensor] = None,
        return_values: bool = False,
    ):
        attn_input = self.attn_norm(hidden_states)
        values_out = None
        if self.uses_gated_deltanet:
            attn_output = self.gated_deltanet(attn_input, padding_mask=padding_mask)
        elif self.uses_lfm2_short_conv:
            attn_output = self.conv(attn_input, padding_mask=padding_mask)
        else:
            # IMPROVEMENT (value residuals): request this layer's post-mix
            # values whenever the model threads value residuals, so the NEXT
            # attention layer can mix them in (ResFormer, Zhou et al. 2024).
            # NOTE the return shape differs (tuple vs tensor), so the call is
            # branched explicitly instead of blindly unpacking a 1-tuple.
            if return_values:
                attn_output, values_out = self.attn(
                    attn_input,
                    attention_mask=attention_mask,
                    prev_values=prev_values,
                    return_values=True,
                )
            else:
                attn_output = self.attn(
                    attn_input,
                    attention_mask=attention_mask,
                    prev_values=prev_values,
                    return_values=False,
                )
        # IMPROVEMENT (pre+post / sandwich norm): normalize the attention output
        # before the residual add (Gemma 2 / Chameleon; Ripple v1.2). Kept as an
        # explicit None check so the default path is byte-identical to before.
        if self.attn_post_norm is not None:
            attn_output = self.attn_post_norm(attn_output)
        hidden_states = hidden_states + self.dropout(attn_output)

        ffn_input = self.ffn_norm(hidden_states)
        if isinstance(self.ffn, SwiGLU):
            ffn_output = self.ffn(ffn_input, active_hidden_size=matformer_hidden_size)
        else:
            if matformer_hidden_size is not None:
                raise ValueError("MatFormer FFN slicing requires a SwiGLU feedforward block")
            ffn_output = self.ffn(ffn_input)
        # IMPROVEMENT (pre+post / sandwich norm): same normalization for the FFN
        # sublayer output as for the attention sublayer above.
        if self.ffn_post_norm is not None:
            ffn_output = self.ffn_post_norm(ffn_output)
        hidden_states = hidden_states + self.dropout(ffn_output)
        # values_out is None unless this is an attention block AND
        # return_values was requested; non-attention mixers contribute nothing
        # to the value-residual chain (next attention layer simply uses its own
        # values, which matches ResFormer's attention-only design).
        if return_values:
            return hidden_states, values_out
        return hidden_states


class ModernDecoderLM(nn.Module):
    """Decoder-only language model with RoPE + RMSNorm stack.

    The model mirrors GPT-style causal LMs but swaps LayerNorm for RMSNorm and
    GELU for SwiGLU, matching PaLM/LLaMA-era design choices.

    Invariants:
        - Token embeddings and LM head share weights when `tie_embeddings=True`.
    Complexity:
        - O(n_layers · seq² · d_model / n_heads) per forward pass.
    """

    def __init__(self, config: ModernLLMConfig) -> None:
        super().__init__()
        self.config = config
        self._quantization_metadata: Optional[dict] = None
        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(config, layer_index=i) for i in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, config.rmsnorm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embed.weight
        self.apply(self._init_weights)
        # IMPROVEMENT (gated attention): `self.apply(_init_weights)` re-initializes
        # EVERY nn.Linear with the model's normal(0.02) scheme, which would
        # overwrite the intentional zero init of the attention output-gate
        # weights. The gates are re-zeroed after the global init so that the
        # documented "all heads start at gate = sigmoid(0) = 0.5" behaviour
        # actually holds at model construction time.
        if config.use_gated_attention:
            for block in self.blocks:
                gate_proj = getattr(getattr(block, "attn", None), "gate_proj", None)
                if isinstance(gate_proj, nn.Linear):
                    nn.init.zeros_(gate_proj.weight)
        if config.residual_init_scale:
            self._apply_residual_init_scale()

    def _apply_residual_init_scale(self) -> None:
        # Megatron-style: scale residual-path output projections by 1/sqrt(2*n_layers)
        # so the variance at depth L stays O(1) regardless of depth.
        scale = 1.0 / math.sqrt(2.0 * self.config.n_layers)
        for block in self.blocks:
            attn_out = getattr(getattr(block, "attn", None), "out_proj", None)
            if isinstance(attn_out, nn.Linear):
                attn_out.weight.data.mul_(scale)
            gated_out = getattr(getattr(block, "gated_deltanet", None), "out_proj", None)
            if isinstance(gated_out, nn.Linear):
                gated_out.weight.data.mul_(scale)
            lfm2_conv_out = getattr(getattr(block, "conv", None), "out_proj", None)
            if isinstance(lfm2_conv_out, nn.Linear):
                lfm2_conv_out.weight.data.mul_(scale)
            ffn = block.ffn
            ffn_out = getattr(ffn, "proj", None)
            if ffn_out is None:
                ffn_out = getattr(ffn, "w2", None)
            if isinstance(ffn_out, nn.Linear):
                ffn_out.weight.data.mul_(scale)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        matformer_granularity: int | Sequence[int] | None = None,
    ) -> Dict[str, Optional[Tensor]]:
        """Causal LM forward pass (to be implemented in Phase 1).

        Pre:
            - input_ids shape: (batch, seq)
            - attention_mask matches shape or is broadcastable.
        Post:
            - returns logits of shape (batch, seq, vocab_size) once implemented.
        """

        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape (batch, seq_len)")
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )

        device = input_ids.device
        matformer_plan = self._resolve_matformer_plan(matformer_granularity, device)
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.long)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")
        attention_mask = attention_mask.to(dtype=torch.float32)

        hidden_states = self.token_embed(input_ids)
        if self.config.scale_embeddings:
            hidden_states = hidden_states * math.sqrt(self.config.d_model)
        hidden_states = self.dropout(hidden_states)

        padding_mask = attention_mask.to(dtype=hidden_states.dtype)
        # IMPROVEMENT (sliding-window attention, Beltagy et al. 2020 / Gemma 3
        # local-global interleave / Ripple SWA tuning): when a sliding window is
        # configured, local layers get a WINDOWED causal bias (keys further than
        # `window` positions back are masked) while the remaining layers keep
        # full causal attention. Both biases are built ONCE here — identical for
        # every layer with the same windowing — instead of per layer, so the
        # extra memory is a single (1, 1, S, S) tensor like the plain path.
        full_bias = self._build_attention_bias(attention_mask, hidden_states.dtype)
        if self.config.sliding_window is not None:
            window_bias = self._build_attention_bias(
                attention_mask, hidden_states.dtype, window=self.config.sliding_window
            )
        else:
            window_bias = None
        swa_layers = (
            set(self.config.sliding_window_layers)
            if self.config.sliding_window_layers is not None
            else None
        )

        # IMPROVEMENT (value residuals, Zhou et al. 2024): when enabled, the
        # model threads each attention layer's post-mix values into the next
        # attention layer, giving deep layers a direct path to shallow-layer
        # value information and mitigating attention concentration. Threaded as
        # explicit function arguments (not module state) so it stays compatible
        # with DDP and torch.compile.
        use_value_residuals = self.config.use_value_residuals
        prev_values = None

        if matformer_plan is None:
            for i, block in enumerate(self.blocks):
                # Per-layer mask selection: a layer is LOCAL when a window is
                # configured AND (no explicit layer list given -> all layers are
                # local) OR the layer index appears in sliding_window_layers.
                layer_bias = full_bias
                if window_bias is not None:
                    if swa_layers is None or i in swa_layers:
                        layer_bias = window_bias
                if use_value_residuals:
                    hidden_states, prev_values = block(
                        hidden_states,
                        layer_bias,
                        padding_mask=padding_mask,
                        prev_values=prev_values,
                        return_values=True,
                    )
                else:
                    hidden_states = block(hidden_states, layer_bias, padding_mask=padding_mask)
        else:
            for i, (block, active_hidden_size) in enumerate(zip(self.blocks, matformer_plan)):
                layer_bias = full_bias
                if window_bias is not None:
                    if swa_layers is None or i in swa_layers:
                        layer_bias = window_bias
                if use_value_residuals:
                    hidden_states, prev_values = block(
                        hidden_states,
                        layer_bias,
                        padding_mask=padding_mask,
                        matformer_hidden_size=active_hidden_size,
                        prev_values=prev_values,
                        return_values=True,
                    )
                else:
                    hidden_states = block(
                        hidden_states,
                        layer_bias,
                        padding_mask=padding_mask,
                        matformer_hidden_size=active_hidden_size,
                    )

        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states)

        # IMPROVEMENT (final logit soft-capping, Gemma 2 §3.2 / arXiv:2408.00118;
        # requested via config.logit_softcapping): squash logits with
        #   logits = cap * tanh(logits / cap)
        # so |logit| < cap stays in a smooth, differentiable envelope instead of
        # being hard-clipped. This bounds logit magnitude in bf16 (preventing
        # inf/NaN in the cross-entropy log-partition) and softens overconfident
        # distributions. NOTE this applies to the RETURNED logits too, so any
        # downstream consumer (sampling, eval) sees the capped distribution
        # exactly like Gemma 2's implementation. None = disabled, raw logits.
        if self.config.logit_softcapping is not None:
            cap = self.config.logit_softcapping
            logits = cap * torch.tanh(logits / cap)

        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            flat_logits = shift_logits.view(-1, self.config.vocab_size)
            flat_labels = shift_labels.view(-1)
            loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100)
            if self.config.z_loss_coef > 0.0:
                # PaLM §5.1 z-loss: penalize log(Z)^2 to keep the logit partition
                # function near 1, which stabilizes bf16 without fp32 softmax.
                valid = flat_labels != -100
                if valid.any():
                    log_z = torch.logsumexp(flat_logits[valid], dim=-1)
                    loss = loss + self.config.z_loss_coef * log_z.pow(2).mean()

        return {"logits": logits, "loss": loss}

    def _resolve_matformer_plan(
        self,
        requested: int | Sequence[int] | None,
        device: torch.device,
    ) -> Optional[list[int]]:
        if requested is not None and not self.config.use_matformer:
            raise ValueError("matformer_granularity requires use_matformer=True")
        if not self.config.use_matformer:
            return None

        if requested is None:
            if self.training and self.config.matformer_train_sample:
                sampled = self._sample_matformer_granularity(device)
                return [sampled] * self.config.n_layers
            requested = self.config.matformer_active_granularity
            if requested is None:
                return None

        allowed = set(self.config.matformer_granularities or [])
        if isinstance(requested, int) and not isinstance(requested, bool):
            return [self._validate_matformer_granularity(requested, allowed)] * self.config.n_layers

        if isinstance(requested, Sequence) and not isinstance(requested, (str, bytes)):
            if len(requested) != self.config.n_layers:
                raise ValueError(
                    f"per-layer matformer_granularity must have length {self.config.n_layers}"
                )
            return [self._validate_matformer_granularity(value, allowed) for value in requested]

        raise ValueError("matformer_granularity must be an int or per-layer sequence of ints")

    def _sample_matformer_granularity(self, device: torch.device) -> int:
        granularities = self.config.matformer_granularities or [self.config.ffn_hidden_size]
        if self.config.matformer_sampling_probs is None:
            index = torch.randint(len(granularities), (), device=device).item()
        else:
            weights = torch.tensor(
                self.config.matformer_sampling_probs,
                device=device,
                dtype=torch.float32,
            )
            index = torch.multinomial(weights, 1).item()
        return granularities[int(index)]

    @staticmethod
    def _validate_matformer_granularity(value: object, allowed: set[int]) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("matformer_granularity values must be integers")
        if value not in allowed:
            raise ValueError("matformer_granularity must be one of matformer_granularities")
        return value

    def _build_attention_bias(
        self,
        attention_mask: Tensor,
        dtype: torch.dtype,
        window: Optional[int] = None,
    ) -> Tensor:
        """Build the additive causal (+padding, +optional sliding-window) bias.

        Args:
            attention_mask: (B, S) padding mask, 1 = real token.
            dtype: dtype for the returned bias.
            window: when set, keys further than `window` positions back of the
                query are masked (sliding-window attention, Beltagy et al. 2020;
                Gemma 3 local layers). Causality and padding are still enforced,
                so this is a strict subset of the full causal pattern.
        Post:
            - returns a (B, 1, S, S) additive bias ready for softmax/SDPA.
        """
        batch_size, seq_len = attention_mask.shape
        device = attention_mask.device
        neg_inf = torch.finfo(dtype).min
        causal_mask = torch.zeros(seq_len, seq_len, device=device, dtype=dtype)
        # IMPROVEMENT (sliding window): keys j are additionally masked when
        # j <= i - window ("too far back"), i.e. allowed keys satisfy
        # i - window < j <= i. The sink columns prepended by MultiHeadAttention
        # are handled separately there (zero bias => always visible), matching
        # StreamingLLM's "sinks are always attendable" behaviour.
        if window is not None:
            # Mask keys too far BACK: j <= i - window lives on/below the -window
            # subdiagonal, so torch.tril (not triu) marks exactly those cells
            # while leaving the causal band untouched.
            too_far = torch.tril(
                torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
                diagonal=-window,
            )
            causal_mask = causal_mask.masked_fill(too_far, neg_inf)
        causal_mask = causal_mask.masked_fill(
            torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1),
            neg_inf,
        )
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        padding_bias = (1.0 - attention_mask).unsqueeze(1).unsqueeze(2) * neg_inf
        return causal_mask + padding_bias.to(dtype)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def iter_quantizable_linear_layers(self) -> Iterator[QuantizableLinearRef]:
        """Yield stable references for opt-in low-bit replacement."""

        for block_idx, block in enumerate(self.blocks):
            attn = getattr(block, "attn", None)
            for attr_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                module = getattr(attn, attr_name, None)
                if isinstance(module, nn.Linear):
                    yield QuantizableLinearRef(
                        module_path=f"blocks.{block_idx}.attn.{attr_name}",
                        parent=block.attn,
                        attr_name=attr_name,
                        module=module,
                        block_index=block_idx,
                        group="attention",
                    )
            gated_deltanet = getattr(block, "gated_deltanet", None)
            for attr_name in ("q_proj", "k_proj", "v_proj", "g_proj", "a_proj", "b_proj", "out_proj"):
                module = getattr(gated_deltanet, attr_name, None)
                if isinstance(module, nn.Linear):
                    yield QuantizableLinearRef(
                        module_path=f"blocks.{block_idx}.gated_deltanet.{attr_name}",
                        parent=gated_deltanet,
                        attr_name=attr_name,
                        module=module,
                        block_index=block_idx,
                        group="gated_deltanet",
                    )
            lfm2_conv = getattr(block, "conv", None)
            for attr_name in ("in_proj", "out_proj"):
                module = getattr(lfm2_conv, attr_name, None)
                if isinstance(module, nn.Linear):
                    yield QuantizableLinearRef(
                        module_path=f"blocks.{block_idx}.conv.{attr_name}",
                        parent=lfm2_conv,
                        attr_name=attr_name,
                        module=module,
                        block_index=block_idx,
                        group="lfm2_conv",
                    )
            for attr_name in ("gate", "proj", "w1", "w2", "w3"):
                module = getattr(block.ffn, attr_name, None)
                if isinstance(module, nn.Linear):
                    yield QuantizableLinearRef(
                        module_path=f"blocks.{block_idx}.ffn.{attr_name}",
                        parent=block.ffn,
                        attr_name=attr_name,
                        module=module,
                        block_index=block_idx,
                        group="ffn",
                    )
        if isinstance(self.lm_head, nn.Linear):
            yield QuantizableLinearRef(
                module_path="lm_head",
                parent=self,
                attr_name="lm_head",
                module=self.lm_head,
                block_index=None,
                group="lm_head",
            )

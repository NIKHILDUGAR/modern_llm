"""Export ModernDecoderLM checkpoints as HuggingFace PreTrainedModels.

Why: the model is a custom nn.Module; the comparison review flagged that
checkpoints can only be used through this repo's loaders. Wrapping it in a
`PreTrainedModel` (model_type="modern_llm") makes it loadable with
`AutoModelForCausalLM.from_pretrained(...)`, usable with HF generate/PEFT/TRL,
and shareable on the Hub — without changing anything about the training stack
(agent.md: minimal edits, optional-dependency import gating).

Design:
- `ModernLMHFConfig(PretrainedConfig)` carries every ModernLLMConfig field as
  a flat attribute, so the exported config.json round-trips losslessly.
- `ModernLMForCausalLM(PreTrainedModel)` holds the real `ModernDecoderLM` as
  `self.model`, so the state dict is IDENTICAL to checkpoint `model_state`
  keys (no remapping, no silent renames). Weight tying is delegated to HF via
  `config.tie_word_embeddings` mirroring `ModernLLMConfig.tie_embeddings`.
- `export_checkpoint_to_hf()` converts a repo `.pt` checkpoint (as written by
  utils/checkpointing.save_checkpoint, carrying `config` metadata) into a
  standard HF directory (config.json + model.safetensors + tokenizer).

transformers is an optional dependency: import this module only where HF
interop is needed; the training pipeline never imports it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

try:  # optional dependency — transformers is not required for training
    from transformers import AutoTokenizer, PretrainedConfig, PreTrainedModel
    from transformers.modeling_outputs import CausalLMOutputWithPast

    _TRANSFORMERS_AVAILABLE = True
except ImportError as _exc:  # pragma: no cover - exercised only without HF
    _TRANSFORMERS_AVAILABLE = False
    _IMPORT_ERROR = _exc


if _TRANSFORMERS_AVAILABLE:

    # Every ModernLLMConfig field mirrored on the HF config (kept in sync with
    # model_config.py; the export validates coverage and fails loudly on a
    # field it does not know, instead of silently dropping architecture knobs).
    _MODERN_LLM_FIELDS = (
        "vocab_size", "d_model", "n_layers", "n_heads", "ffn_hidden_size",
        "max_seq_len", "rmsnorm_eps", "dropout", "initializer_range",
        "rope_theta", "rope_scaling", "rope_pairing", "use_rope",
        "use_attention_sinks", "num_attention_sinks", "use_swiglu",
        "swiglu_multiplier", "use_gqa", "gqa_groups", "use_qk_norm",
        "use_moe", "tie_embeddings", "scale_embeddings", "residual_init_scale",
        "z_loss_coef", "logit_softcapping", "ffn_activation_clamp",
        "sandwich_norm", "use_gated_attention", "use_value_residuals",
        "nope_layers", "sliding_window", "sliding_window_layers",
        "sequence_mixer", "gated_deltanet_layers", "gated_deltanet_num_heads",
        "gated_deltanet_conv_kernel", "lfm2_attention_layers",
        "lfm2_conv_kernel", "lfm2_conv_bias", "use_matformer",
        "matformer_granularities", "matformer_train_sample",
        "matformer_sampling_probs", "matformer_active_granularity",
    )

    class ModernLMHFConfig(PretrainedConfig):
        """HF config for ModernDecoderLM (model_type='modern_llm')."""

        model_type = "modern_llm"

        def __init__(self, moe_config: Optional[dict] = None, **kwargs) -> None:
            super().__init__(**kwargs)
            for field in _MODERN_LLM_FIELDS:
                setattr(self, field, kwargs.get(field, getattr(self, field, None)))
            # Nested MoE config rides along as a plain dict (JSON-safe).
            self.moe_config = moe_config
            # HF's tying flag mirrors ModernLLMConfig.tie_embeddings; when
            # unset by the caller, tie_word_embeddings defaults to True in
            # PretrainedConfig, so keep them consistent explicitly.
            if "tie_embeddings" in kwargs:
                self.tie_word_embeddings = bool(kwargs["tie_embeddings"])

    class ModernLMForCausalLM(PreTrainedModel):
        """`PreTrainedModel` wrapper exposing ModernDecoderLM to HF APIs.

        The state dict is exactly the checkpoint's model_state (keys prefixed
        with `model.` only because the decoder lives under self.model —
        handled by from-modern-checkpoint loading below)."""

        config_class = ModernLMHFConfig
        base_model_prefix = "modern_lm"
        supports_gradient_checkpointing = True
        # The decoder lives under self.model, so tied keys are prefixed
        # accordingly. transformers >=5 expects a {target: source} mapping
        # (v4 used a plain list; the dict still satisfies save_pretrained's
        # shared-tensor detection there via .keys()).
        _tied_weights_keys = {
            "model.lm_head.weight": "model.token_embed.weight",
        }

        def __init__(self, config: ModernLMHFConfig) -> None:
            super().__init__(config)
            from modern_llm.config.model_config import MoEConfig, ModernLLMConfig
            from modern_llm.models.transformer import ModernDecoderLM

            payload = {f: getattr(config, f) for f in _MODERN_LLM_FIELDS}
            if config.moe_config is not None:
                payload["moe_config"] = (
                    config.moe_config
                    if isinstance(config.moe_config, MoEConfig)
                    else MoEConfig(**config.moe_config)
                )
            self.model = ModernDecoderLM(ModernLLMConfig(**payload))
            self.post_init()

        def get_input_embeddings(self):
            return self.model.token_embed

        def set_input_embeddings(self, value) -> None:
            self.model.token_embed = value

        def get_output_embeddings(self):
            return self.model.lm_head

        def set_output_embeddings(self, value) -> None:
            self.model.lm_head = value

        def forward(
            self,
            input_ids: Tensor,
            attention_mask: Optional[Tensor] = None,
            labels: Optional[Tensor] = None,
            **kwargs,  # tolerate cache/position_ids kwargs from HF generate
        ) -> "CausalLMOutputWithPast":
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            return CausalLMOutputWithPast(
                loss=out.get("loss"),
                logits=out["logits"],
            )

    def _register_config() -> None:
        """Register the config class with AutoConfig across transformers versions.

        transformers >=5 changed the signature to register(model_type, config);
        v4 took register(config) alone.
        """
        from transformers import AutoConfig

        try:
            AutoConfig.register(ModernLMHFConfig)  # transformers < 5
        except TypeError:
            AutoConfig.register(ModernLMHFConfig.model_type, ModernLMHFConfig)  # >= 5

    def register_with_autoclasses() -> None:
        """Register modern_llm with AutoConfig / AutoModelForCausalLM."""
        from transformers import AutoModelForCausalLM

        _register_config()
        AutoModelForCausalLM.register(ModernLMHFConfig, ModernLMForCausalLM)


def _require_transformers() -> None:
    if not _TRANSFORMERS_AVAILABLE:
        raise ImportError(
            "HF export requires the 'transformers' package "
            f"(pip install transformers); original import error: {_IMPORT_ERROR}"
        )


def hf_config_from_modern_llm(config) -> "ModernLMHFConfig":
    """Build ModernLMHFConfig from a ModernLLMConfig instance."""
    _require_transformers()
    from modern_llm.config.model_config import MoEConfig

    payload = {f: getattr(config, f) for f in _MODERN_LLM_FIELDS}
    moe = getattr(config, "moe_config", None)
    moe_dict = None
    if isinstance(moe, MoEConfig):
        moe_dict = {
            "num_experts": moe.num_experts,
            "top_k": moe.top_k,
            "dropout": moe.dropout,
            "capacity_factor": moe.capacity_factor,
        }
    return ModernLMHFConfig(moe_config=moe_dict, **payload)


def _clean_checkpoint_config(raw: dict) -> dict:
    """Normalise a checkpoint's config metadata into ModernLLMConfig kwargs."""
    cfg = dict(raw)
    if "num_layers" in cfg and "n_layers" not in cfg:
        cfg["n_layers"] = cfg.pop("num_layers")
    if "max_position_embeddings" in cfg and "max_seq_len" not in cfg:
        cfg["max_seq_len"] = cfg.pop("max_position_embeddings")
    # Nested dataclasses that were saved via __dict__ come back as plain dicts.
    if isinstance(cfg.get("moe_config"), dict):
        from modern_llm.config.model_config import MoEConfig

        cfg["moe_config"] = MoEConfig(**cfg["moe_config"])
    known = set(_MODERN_LLM_FIELDS) | {"moe_config"}
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(
            f"checkpoint config has fields the HF exporter does not know: "
            f"{sorted(unknown)}; refusing to drop architecture knobs silently "
            "(update _MODERN_LLM_FIELDS in hf/export.py first)"
        )
    return cfg


def export_checkpoint_to_hf(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    tokenizer_path: Optional[str] = None,
    safe_serialization: bool = True,
) -> Path:
    """Convert a repo .pt checkpoint into a standard HF model directory.

    Pre:  checkpoint written by utils/checkpointing.save_checkpoint carrying
          `config` metadata; transformers installed; tokenizer available
          (defaults to the repo's 16k BPE when present, else the legacy
          cl100k name, matching _eval_common.DEFAULT_TOKENIZER semantics).
    Post: output_dir contains config.json + model weights + tokenizer files;
          returns the resolved output path.
    """
    _require_transformers()
    from modern_llm.config.model_config import ModernLLMConfig
    from modern_llm.utils.checkpointing import load_checkpoint

    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    checkpoint = load_checkpoint(checkpoint_path)
    if not checkpoint.get("config"):
        raise ValueError(f"checkpoint {checkpoint_path} carries no config metadata; "
                         "the HF exporter needs it to rebuild the architecture")

    clean = _clean_checkpoint_config(checkpoint["config"])
    mlm_config = ModernLLMConfig(**clean)
    hf_config = hf_config_from_modern_llm(mlm_config)

    model = ModernLMForCausalLM(hf_config)
    state = checkpoint["model_state"]
    # Strip compile wrappers if any leaked into the checkpoint.
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    missing, unexpected = model.model.load_state_dict(state, strict=False)
    # Tied checkpoints legitimately omit lm_head.weight (shared tensor with
    # token_embed.weight); HF re-ties via config.tie_word_embeddings.
    allow_missing = {"model.lm_head.weight"} if mlm_config.tie_embeddings else set()
    real_missing = {k for k in missing} - allow_missing
    if real_missing or unexpected:
        raise ValueError(
            f"checkpoint/architecture mismatch: missing={sorted(real_missing)} "
            f"unexpected={sorted(unexpected)}"
        )

    model.save_pretrained(output_dir, safe_serialization=safe_serialization)

    # Tokenizer: explicit override -> repo BPE -> legacy cl100k fallback
    # (same resolution order as scripts/evaluation/_eval_common.py).
    if tokenizer_path is None:
        repo_bpe = Path(__file__).resolve().parents[3] / "tokenizers" / "cl_small_bpe_16k"
        tokenizer_path = str(repo_bpe) if repo_bpe.exists() else "Xenova/text-embedding-ada-002"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.save_pretrained(output_dir)

    # Generation defaults matching the repo's sampling conventions.
    generation_config = {
        "bos_token_id": tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        "do_sample": False,
        "max_new_tokens": 128,
    }
    (output_dir / "generation_config.json").write_text(json.dumps(generation_config, indent=2))

    return output_dir

"""Round-trip tests: ModernDecoderLM checkpoint -> HF PreTrainedModel directory.

CPU-only, no network required for the export itself; the tokenizer leg uses
the repo's local 16k BPE when present and is skipped otherwise (agent.md:
unit tests must not require network).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="HF export tests require torch")
pytest.importorskip("transformers", reason="HF export tests require transformers")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from modern_llm.config.model_config import ModernLLMConfig  # noqa: E402
from modern_llm.hf.export import (  # noqa: E402
    ModernLMForCausalLM,
    ModernLMHFConfig,
    export_checkpoint_to_hf,
    hf_config_from_modern_llm,
)
from modern_llm.models.transformer import ModernDecoderLM  # noqa: E402
from modern_llm.utils.checkpointing import save_checkpoint  # noqa: E402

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

_REPO_BPE = PROJECT_ROOT / "tokenizers" / "cl_small_bpe_16k"


def _make_model() -> ModernDecoderLM:
    return ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))


def _checkpoint(tmp_path: Path, model: ModernDecoderLM) -> Path:
    """Write a checkpoint in the exact format the Trainer produces."""
    path = tmp_path / "tiny.pt"
    save_checkpoint(
        path,
        model_state=model.state_dict(),
        optimizer_state=None,
        step=0,
        run_name="hf-export-test",
        config={k: v for k, v in model.config.__dict__.items() if not k.startswith("_")},
    )
    return path


def _logits(model, ids):
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
    return out["logits"]


def _register_for_auto():
    from transformers import AutoModelForCausalLM

    from modern_llm.hf.export import _register_config

    _register_config()
    AutoModelForCausalLM.register(ModernLMHFConfig, ModernLMForCausalLM)


def test_hf_config_round_trip_fields():
    mlm = ModernLLMConfig(**TINY_CONFIG_KWARGS)
    hf_cfg = hf_config_from_modern_llm(mlm)
    for field in (
        "vocab_size", "d_model", "n_layers", "n_heads", "ffn_hidden_size",
        "max_seq_len", "rope_theta", "use_gqa", "sequence_mixer",
    ):
        assert getattr(hf_cfg, field) == getattr(mlm, field)
    assert hf_cfg.tie_word_embeddings == mlm.tie_embeddings
    assert hf_cfg.model_type == "modern_llm"


def test_export_and_reload_same_logits_tied(tmp_path):
    model = _make_model()
    ids = torch.randint(0, 64, (1, 16))
    original = _logits(model, ids)

    out_dir = export_checkpoint_to_hf(_checkpoint(tmp_path, model), tmp_path / "hf_out")
    assert (out_dir / "config.json").exists()

    _register_for_auto()
    from transformers import AutoModelForCausalLM

    reloaded = AutoModelForCausalLM.from_pretrained(out_dir)
    reloaded.eval()

    # The state dict keys under self.model match the checkpoint 1:1.
    ckpt_keys = set(model.state_dict().keys())
    hf_keys = {k.replace("model.", "", 1) for k in reloaded.state_dict().keys()}
    assert ckpt_keys == hf_keys

    reloaded_logits = _logits(reloaded, ids)
    # bf16-free CPU float32 path: expect near-exact reproduction.
    assert torch.allclose(original, reloaded_logits, atol=1e-6)


def test_export_untied_model(tmp_path):
    kwargs = dict(TINY_CONFIG_KWARGS)
    kwargs["tie_embeddings"] = False
    model = ModernDecoderLM(ModernLLMConfig(**kwargs))
    ids = torch.randint(0, 64, (1, 16))
    original = _logits(model, ids)

    out_dir = export_checkpoint_to_hf(_checkpoint(tmp_path, model), tmp_path / "hf_untied")
    _register_for_auto()
    from transformers import AutoModelForCausalLM

    reloaded = AutoModelForCausalLM.from_pretrained(out_dir)
    reloaded.eval()
    assert torch.allclose(original, _logits(reloaded, ids), atol=1e-6)


def test_export_rejects_unknown_config_fields(tmp_path):
    model = _make_model()
    path = _checkpoint(tmp_path, model)
    import torch as _t

    payload = _t.load(path, weights_only=False)
    payload["config"]["totally_new_knob"] = 42
    _t.save(payload, path)
    with pytest.raises(ValueError, match="does not know"):
        export_checkpoint_to_hf(path, tmp_path / "hf_bad")


def test_export_rejects_checkpoint_without_config(tmp_path):
    model = _make_model()
    path = tmp_path / "no_config.pt"
    save_checkpoint(path, model_state=model.state_dict(), optimizer_state=None)
    with pytest.raises(ValueError, match="no config metadata"):
        export_checkpoint_to_hf(path, tmp_path / "hf_no_cfg")


@pytest.mark.skipif(not _REPO_BPE.exists(), reason="repo 16k BPE tokenizer not present")
def test_export_includes_tokenizer_and_generation_config(tmp_path):
    model = _make_model()
    out_dir = export_checkpoint_to_hf(_checkpoint(tmp_path, model), tmp_path / "hf_tok")
    assert (out_dir / "tokenizer_config.json").exists()
    import json

    gen = json.loads((out_dir / "generation_config.json").read_text())
    assert "eos_token_id" in gen and "pad_token_id" in gen

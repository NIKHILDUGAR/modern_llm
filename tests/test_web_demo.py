"""CPU tests for the WebUI chat core (scripts/web_demo.py).

Streamlit itself is not imported at module scope of web_demo (it lives in
main()), so the generation core is testable without the dependency.
Network-free, torch import-gated (agent.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="WebUI core tests require torch")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_ROOT), str(PROJECT_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import web_demo  # noqa: E402
from modern_llm.config.model_config import ModernLLMConfig  # noqa: E402
from modern_llm.models.transformer import ModernDecoderLM  # noqa: E402

TINY_CONFIG_KWARGS = dict(
    vocab_size=64,
    d_model=16,
    n_layers=2,
    n_heads=2,
    ffn_hidden_size=32,
    max_seq_len=64,
    use_attention_sinks=False,
    residual_init_scale=False,
)


class StubTokenizer:
    eos_token_id = 63
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1 + (ord(c) % 50) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


@pytest.fixture()
def loaded_web_model():
    web_demo.MODEL_STATE["model"] = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    web_demo.MODEL_STATE["tokenizer"] = StubTokenizer()
    web_demo.MODEL_STATE["name"] = "tiny"
    web_demo.MODEL_STATE["loaded"] = True
    yield
    web_demo.MODEL_STATE.update(model=None, tokenizer=None, name=None, loaded=False)


def test_chat_response_returns_text(loaded_web_model):
    out = web_demo.chat_response([{"role": "user", "content": "Hi"}], max_new_tokens=8)
    assert isinstance(out, str)


def test_chat_response_requires_load():
    assert not web_demo.MODEL_STATE["loaded"]
    with pytest.raises(RuntimeError, match="model not loaded"):
        web_demo.chat_response([{"role": "user", "content": "Hi"}])


def test_messages_to_prompt_format():
    history = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]
    prompt = web_demo.messages_to_prompt(history, web_demo.DEFAULT_PROMPT_TEMPLATE)
    assert prompt.startswith("System: Be terse.")
    assert "User: Hello" in prompt
    assert "Assistant: Hi!" in prompt
    assert prompt.endswith("\n\nAssistant:")


def test_generate_text_deterministic_at_zero_temperature(loaded_web_model):
    out1 = web_demo.generate_text("Hello", max_new_tokens=5, temperature=0.0, top_p=1.0)
    out2 = web_demo.generate_text("Hello", max_new_tokens=5, temperature=0.0, top_p=1.0)
    assert out1 == out2  # greedy path is deterministic

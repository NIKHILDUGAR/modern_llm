"""CPU tests for the OpenAI-compatible API server (scripts/serve_openai_api.py).

Uses fastapi TestClient against a tiny ModernDecoderLM checkpoint — no
network, no real uvicorn (agent.md). fastapi import-gated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="API server tests require torch")
pytest.importorskip("fastapi", reason="API server tests require fastapi")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_ROOT), str(PROJECT_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi.testclient import TestClient  # noqa: E402

import serve_openai_api as api  # noqa: E402
from modern_llm.config.model_config import ModernLLMConfig  # noqa: E402
from modern_llm.models.transformer import ModernDecoderLM  # noqa: E402
from modern_llm.utils.checkpointing import save_checkpoint  # noqa: E402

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


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    model = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    ckpt = tmp / "tiny.pt"
    save_checkpoint(
        ckpt,
        model_state=model.state_dict(),
        optimizer_state=None,
        step=0,
        run_name="api-test",
        config={k: v for k, v in model.config.__dict__.items() if not k.startswith("_")},
    )
    # Load through the eval-common loader to exercise the real serving path.
    from _eval_common import load_scratch_model

    loaded_model, _ = load_scratch_model(str(ckpt), "cpu")
    api.MODEL_STATE["model"] = loaded_model
    api.MODEL_STATE["tokenizer"] = StubTokenizer()
    api.MODEL_STATE["name"] = "tiny"
    # Explicit stub tokenizer: the startup hook would otherwise load the
    # default 16k BPE, whose ids are out of range for the 64-vocab test model
    # (documented mismatch the server now warns about).
    app = api.create_app(str(ckpt), api.DEFAULT_PROMPT_TEMPLATE, tokenizer=StubTokenizer())
    with TestClient(app) as c:
        yield c


def test_health_and_models(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    r = client.get("/v1/models")
    assert r.status_code == 200
    data = r.json()["data"]
    assert data[0]["id"] == "tiny" and data[0]["object"] == "model"


def test_chat_completions_non_stream(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "tiny"
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "stop"
    assert isinstance(choice["message"]["content"], str)


def test_chat_completions_stream(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "stream": True,
    })
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    lines = [ln for ln in r.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_completions_endpoint(client):
    r = client.post("/v1/completions", json={"prompt": "Once upon a time", "max_tokens": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["finish_reason"] == "stop"


def test_messages_to_prompt_format():
    msgs = [
        api.ChatMessage(role="system", content="Be terse."),
        api.ChatMessage(role="user", content="Hello"),
        api.ChatMessage(role="assistant", content="Hi!"),
        api.ChatMessage(role="user", content="Bye"),
    ]
    prompt = api.messages_to_prompt(msgs, api.DEFAULT_PROMPT_TEMPLATE)
    assert prompt.startswith("System: Be terse.")
    assert "User: Hello" in prompt
    assert "Assistant: Hi!" in prompt
    assert prompt.endswith("\n\nAssistant:")

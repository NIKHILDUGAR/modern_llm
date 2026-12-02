#!/usr/bin/env python3
"""OpenAI-compatible API server for modern_llm checkpoints.

Serves a trained checkpoint behind the /v1/chat/completions and
/v1/completions endpoints so any OpenAI-SDK client (chat UIs, agents,
nikhileval-style harnesses) can talk to the local model. Streaming uses
server-sent events in the OpenAI `chat.completion.chunk` shape.

Usage:
    python scripts/serve_openai_api.py --checkpoint experiments/runs/sft/sft_final.pt
    python scripts/serve_openai_api.py --checkpoint gpt2 --port 8000   # HF id works too

Dependencies: fastapi + uvicorn (import-gated with a clear install hint);
model loading reuses scripts/evaluation/_eval_common.load_scratch_model so
both .pt checkpoints and HF hub ids work, and the tokenizer resolution matches
the eval sweep exactly (16k BPE -> legacy cl100k -> MODERN_LLM_TOKENIZER env).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
# _eval_common resolves tokenizer + device the same way the eval sweep does.
EVAL_DIR = PROJECT_ROOT / "scripts" / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

try:
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel, Field
except ImportError as _exc:  # pragma: no cover
    print(
        f"[serve] missing server dependency ({_exc}). Install with:\n"
        "    pip install fastapi uvicorn",
        file=sys.stderr,
    )
    sys.exit(1)

import torch

MODEL_STATE: Dict[str, object] = {"model": None, "tokenizer": None, "name": None}

DEFAULT_PROMPT_TEMPLATE = "{text}\n\nAssistant:"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = Field(default=128, ge=1, le=2048)
    stream: bool = False


class CompletionRequest(BaseModel):
    model: Optional[str] = None
    prompt: str
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = Field(default=128, ge=1, le=2048)
    stream: bool = False


def messages_to_prompt(messages: List[ChatMessage], template: str) -> str:
    """Flatten an OpenAI message list into the training prompt format.

    The 16k BPE tokenizer has no chat template; the SFT stage trains on
    "User: ...\nAssistant:" style prompts, so we reconstruct that here
    (documented format — agent.md: never compare evals across prompt formats
    without flagging it).
    """
    parts: List[str] = []
    for msg in messages:
        role = msg.role.strip().lower()
        content = str(msg.content).strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"System: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"User: {content}")
    return template.format(text="\n".join(parts))


@torch.no_grad()
def generate_response(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    """Sampling decode (temperature/top-p) with EOS stop; no KV cache by design."""
    import torch as _torch

    model = MODEL_STATE["model"]
    tokenizer = MODEL_STATE["tokenizer"]
    max_len = getattr(model.config, "max_seq_len", 1024)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(prompt_ids) >= max_len - max_new_tokens:
        prompt_ids = prompt_ids[-(max_len - max_new_tokens):]

    ids = list(prompt_ids)
    produced: List[int] = []
    eos = tokenizer.eos_token_id
    device = next(model.parameters()).device
    for _ in range(max_new_tokens):
        input_ids = _torch.tensor([ids], device=device, dtype=_torch.long)
        logits = model(input_ids=input_ids)["logits"]
        next_logits = logits[0, -1].float()
        if temperature > 0 and temperature != 1.0:
            next_logits = next_logits / temperature
        if top_p < 1.0:
            sorted_logits, sorted_idx = _torch.sort(next_logits, descending=True)
            probs = _torch.softmax(sorted_logits, dim=-1)
            cum = _torch.cumsum(probs, dim=-1)
            remove = cum - probs > top_p
            sorted_logits[remove] = float("-inf")
            probs = _torch.softmax(sorted_logits, dim=-1)
            next_token = int(sorted_idx[_torch.multinomial(probs, 1)].item())
        elif temperature <= 0:
            next_token = int(next_logits.argmax().item())
        else:
            probs = _torch.softmax(next_logits, dim=-1)
            next_token = int(_torch.multinomial(probs, 1).item())
        ids.append(next_token)
        produced.append(next_token)
        if eos is not None and next_token == eos:
            break
    return tokenizer.decode(produced, skip_special_tokens=True)


def _completion_payload(text: str, request_model: str, finish_reason: str) -> dict:
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": request_model,
        "choices": [
            {"index": 0, "text": text, "finish_reason": finish_reason}
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _chat_payload(text: str, request_model: str, finish_reason: str) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _stream_chunks(base: dict, text: str, object_type: str):
    """Yield OpenAI-style SSE chunks; one final [DONE] sentinel.

    Chunks are 24-char slices so clients see incremental tokens even though
    generation is non-incremental (no KV cache).
    """
    base = dict(base)
    base["object"] = object_type
    pieces = [text[i:i + 24] for i in range(0, len(text), 24)] or [""]
    for piece in pieces:
        chunk = dict(base)
        chunk["choices"] = [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]
        yield f"data: {json.dumps(chunk)}\n\n"
    final = dict(base)
    final["choices"] = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"


def create_app(
    checkpoint: str,
    prompt_template: str,
    tokenizer_name: Optional[str] = None,
    tokenizer=None,
) -> FastAPI:
    """Build the FastAPI app.

    tokenizer_name: forwarded to load_scratch_model for .pt checkpoints
        (resolution order matches the eval sweep).
    tokenizer: an explicit PRE-BUILT tokenizer object wins over everything —
        otherwise the startup hook loads the default one, which may not match
        the checkpoint's vocab (a real bug we hit: encoding prompts with the
        16k BPE into a 64-vocab test model produced out-of-range ids).
    """
    app = FastAPI(title="modern_llm OpenAI-compatible API", version="1.0")

    @app.on_event("startup")
    def _load() -> None:
        from _eval_common import load_scratch_model

        if tokenizer_name:
            model, loaded_tokenizer = load_scratch_model(checkpoint, "cpu", tokenizer_name)
        else:
            model, loaded_tokenizer = load_scratch_model(checkpoint, "cpu")
        MODEL_STATE["model"] = model
        MODEL_STATE["tokenizer"] = tokenizer if tokenizer is not None else loaded_tokenizer
        MODEL_STATE["name"] = Path(checkpoint).stem if checkpoint.endswith(".pt") else checkpoint

        tok = MODEL_STATE["tokenizer"]
        tok_vocab = int(getattr(tok, "vocab_size", 0) or 0)
        model_vocab = int(model.config.vocab_size)
        if tok_vocab and tok_vocab != model_vocab:
            print(
                f"[serve] WARN: tokenizer vocab ({tok_vocab}) != model vocab "
                f"({model_vocab}); token ids outside the model range will fail "
                "at embedding. Pass --tokenizer matching the checkpoint.",
                flush=True,
            )
        print(f"[serve] loaded {checkpoint} on {next(model.parameters()).device}", flush=True)

    @app.get("/v1/models")
    def list_models() -> dict:
        return {
            "object": "list",
            "data": [{"id": MODEL_STATE["name"], "object": "model", "owned_by": "modern_llm"}],
        }

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": MODEL_STATE["model"] is not None}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        if MODEL_STATE["model"] is None:
            return {"error": "model not loaded"}
        request_model = req.model or MODEL_STATE["name"]
        prompt = messages_to_prompt(req.messages, prompt_template)
        text = generate_response(prompt, req.max_tokens, req.temperature, req.top_p)
        base = _chat_payload(text, request_model, "stop")
        if req.stream:
            return StreamingResponse(
                _stream_chunks(base, text, "chat.completion.chunk"),
                media_type="text/event-stream",
            )
        return base

    @app.post("/v1/completions")
    def completions(req: CompletionRequest):
        if MODEL_STATE["model"] is None:
            return {"error": "model not loaded"}
        request_model = req.model or MODEL_STATE["name"]
        text = generate_response(req.prompt, req.max_tokens, req.temperature, req.top_p)
        base = _completion_payload(text, request_model, "stop")
        if req.stream:
            return StreamingResponse(
                _stream_chunks(base, text, "text_completion.chunk"),
                media_type="text/event-stream",
            )
        return base

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI-compatible API server")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help=".pt checkpoint path or HF model id")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt-template", type=str, default=DEFAULT_PROMPT_TEMPLATE,
                        help="'{text}' placeholder template for chat prompts")
    args = parser.parse_args()

    app = create_app(args.checkpoint, args.prompt_template, tokenizer_name=args.tokenizer)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())

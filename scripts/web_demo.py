#!/usr/bin/env python3
"""Streamlit chat WebUI for modern_llm checkpoints.

Usage:
    streamlit run scripts/web_demo.py -- --checkpoint experiments/runs/sft/sft_final.pt
    streamlit run scripts/web_demo.py -- --checkpoint gpt2          # HF id works too

Dependencies: streamlit (import-gated with a clear install hint). Generation
reuses the same decode loop as scripts/serve_openai_api.py (temperature/top-p,
EOS stop, no KV cache) via `chat_response`, which is import-safe without
streamlit so tests can exercise it directly (see tests/test_web_demo.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
EVAL_DIR = PROJECT_ROOT / "scripts" / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

MODEL_STATE = {"model": None, "tokenizer": None, "name": None, "loaded": False}

DEFAULT_PROMPT_TEMPLATE = "{text}\n\nAssistant:"


def load_model(checkpoint: str, tokenizer_name: Optional[str] = None, tokenizer=None) -> None:
    """Load the checkpoint into MODULE_STATE (shared by UI and tests)."""
    from _eval_common import load_scratch_model

    if tokenizer_name:
        model, tok = load_scratch_model(checkpoint, "cpu", tokenizer_name)
    else:
        model, tok = load_scratch_model(checkpoint, "cpu")
    MODEL_STATE["model"] = model
    MODEL_STATE["tokenizer"] = tokenizer if tokenizer is not None else tok
    MODEL_STATE["name"] = Path(checkpoint).stem if checkpoint.endswith(".pt") else checkpoint
    MODEL_STATE["loaded"] = True
    tok_vocab = int(getattr(MODEL_STATE["tokenizer"], "vocab_size", 0) or 0)
    model_vocab = int(model.config.vocab_size)
    if tok_vocab and tok_vocab != model_vocab:
        print(
            f"[web_demo] WARN: tokenizer vocab ({tok_vocab}) != model vocab "
            f"({model_vocab}); pass --tokenizer matching the checkpoint.",
            flush=True,
        )


@torch.no_grad()
def generate_text(
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Sampling decode (temperature/top-p, EOS stop) — same loop as the API server."""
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
        input_ids = torch.tensor([ids], device=device, dtype=torch.long)
        logits = model(input_ids=input_ids)["logits"]
        next_logits = logits[0, -1].float()
        if temperature > 0:
            next_logits = next_logits / max(temperature, 1e-5)
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            remove = cum - probs > top_p
            sorted_logits[remove] = float("-inf")
            probs = torch.softmax(sorted_logits, dim=-1)
            next_token = int(sorted_idx[torch.multinomial(probs, 1)].item())
        elif temperature <= 0:
            next_token = int(next_logits.argmax().item())
        else:
            probs = torch.softmax(next_logits, dim=-1)
            next_token = int(torch.multinomial(probs, 1).item())
        ids.append(next_token)
        produced.append(next_token)
        if eos is not None and next_token == eos:
            break
    return tokenizer.decode(produced, skip_special_tokens=True)


def messages_to_prompt(messages: List[dict], template: str) -> str:
    """Flatten chat history into the SFT training format (same as API server)."""
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"System: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"User: {content}")
    return template.format(text="\n".join(parts))


def chat_response(messages: List[dict], max_new_tokens: int = 128,
                  temperature: float = 0.7, top_p: float = 0.9,
                  template: str = DEFAULT_PROMPT_TEMPLATE) -> str:
    """Single-turn entry point used by the UI and importable for tests."""
    if not MODEL_STATE["loaded"]:
        raise RuntimeError("model not loaded; call load_model() first")
    prompt = messages_to_prompt(messages, template)
    return generate_text(prompt, max_new_tokens, temperature, top_p)


def main() -> int:
    parser = argparse.ArgumentParser(description="modern_llm Streamlit WebUI")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help=".pt checkpoint path or HF model id")
    parser.add_argument("--tokenizer", type=str, default=None)
    args, _ = parser.parse_known_args()

    try:
        import streamlit as st
    except ImportError:
        print(
            "[web_demo] streamlit is not installed. Install with:\n"
            "    pip install streamlit\n"
            "then re-run: streamlit run scripts/web_demo.py -- --checkpoint <ckpt>",
            file=sys.stderr,
        )
        return 1

    st.set_page_config(page_title="modern_llm chat", page_icon="ᯤ", layout="centered")
    st.title("modern_llm chat")
    st.caption(f"checkpoint: `{args.checkpoint}`")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if not MODEL_STATE["loaded"]:
        with st.spinner("Loading model..."):
            load_model(args.checkpoint, tokenizer_name=args.tokenizer)
        st.success(f"Loaded {MODEL_STATE['name']}")

    # Sidebar: generation controls.
    with st.sidebar:
        st.header("Generation")
        temperature = st.slider("temperature", 0.0, 1.5, 0.7, 0.05)
        top_p = st.slider("top-p", 0.1, 1.0, 0.9, 0.05)
        max_new_tokens = st.slider("max new tokens", 16, 512, 128, 16)
        if st.button("Clear conversation"):
            st.session_state["messages"] = []
            st.rerun()

    # Render history.
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input.
    user_text = st.chat_input("Say something...")
    if user_text:
        st.session_state["messages"].append({"role": "user", "content": user_text})
        with st.chat_message("user"):
            st.markdown(user_text)
        with st.chat_message("assistant"):
            with st.spinner("Generating..."):
                reply = chat_response(
                    st.session_state["messages"],
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            st.markdown(reply)
        st.session_state["messages"].append({"role": "assistant", "content": reply})

    return 0


if __name__ == "__main__":
    sys.exit(main())

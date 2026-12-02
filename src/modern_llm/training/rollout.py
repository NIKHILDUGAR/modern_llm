"""Shared rollout / generation utilities for the RL trainers (PPO, GRPO, CISPO).

Everything here is implemented from scratch with PyTorch primitives (no trl /
transformers generate loop) so the RL trainers stay self-contained. The model
does not expose an incremental KV cache, so generation re-runs the full prefix
each step — fine at the 26M-125M scale this repo targets.

Paper anchors:
- PPO rollout/clip objective: Schulman et al., 2017 (arXiv:1707.06347).
- GRPO group sampling: Shao et al., 2024 (arXiv:2402.03300, DeepSeekMath).
- Reward = verifiable outcome (answer match) per RLVR: Lambert et al., 2024
  (Tulu 3 RLVR); the pluggable reward callable keeps RLAIF reward models an
  opt-in drop-in.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset


@dataclass
class RolloutConfig:
    """Decoding hyperparameters shared by every RL trainer."""

    max_new_tokens: int = 128
    max_prompt_tokens: int = 256
    num_generations: int = 4  # rollouts sampled per prompt (G in GRPO)
    temperature: float = 1.0
    top_p: float = 1.0


@dataclass
class Rollout:
    """One sampled completion and its bookkeeping tensors."""

    prompt_ids: List[int]
    response_ids: List[int]
    old_logprobs: List[float] = field(default_factory=list)
    reward: float = 0.0


def top_p_filtering(
    logits: Tensor,
    top_p: float = 1.0,
    filter_value: float = float("-inf"),
) -> Tensor:
    """Nucleus (top-p) filtering over the last logits dim (Holtzman et al., 2019)."""
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(probs, dim=-1)
    # Remove tokens with cumulative probability above the threshold, but keep
    # the first token above the threshold so the set is never empty.
    remove = cumulative - probs > top_p
    sorted_logits[remove] = filter_value
    return torch.full_like(logits, filter_value).scatter(
        -1, sorted_indices, sorted_logits
    )


@torch.no_grad()
def sample_rollouts(
    model,
    tokenizer,
    prompts: Sequence[str],
    device: torch.device,
    rollout_cfg: RolloutConfig,
) -> List[Rollout]:
    """Sample `num_generations` completions per prompt with temperature/top-p.

    Pre:  model in eval mode (caller's responsibility), tokenizer with a
          pad/eos token id.
    Post: one flat list, len == len(prompts) * num_generations, each Rollout
          holding the encoded prompt, sampled response ids, and the sampling
          policy's per-token log-probs (needed for the PPO importance ratio).
    """
    eos_id = tokenizer.eos_token_id
    rollouts: List[Rollout] = []
    model.eval()
    for prompt_text in prompts:
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)[
            : rollout_cfg.max_prompt_tokens
        ]
        for _ in range(rollout_cfg.num_generations):
            ids = list(prompt_ids)
            old_logprobs: List[float] = []
            finished = False
            for _ in range(rollout_cfg.max_new_tokens):
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))["logits"]
                next_logits = logits[0, -1].float() / max(rollout_cfg.temperature, 1e-5)
                next_logits = top_p_filtering(next_logits, top_p=rollout_cfg.top_p)
                probs = torch.softmax(next_logits, dim=-1)
                next_token = int(torch.multinomial(probs, 1).item())
                logprob = float(torch.log_softmax(next_logits, dim=-1)[next_token].item())
                ids.append(next_token)
                old_logprobs.append(logprob)
                if next_token == eos_id:
                    finished = True
                    break
            response_ids = ids[len(prompt_ids):]
            if not finished and response_ids and response_ids[-1] == eos_id:
                response_ids = response_ids[:-1]
                old_logprobs = old_logprobs[:-1]
            rollouts.append(
                Rollout(prompt_ids=list(prompt_ids), response_ids=response_ids, old_logprobs=old_logprobs)
            )
    return rollouts


def sequences_from_rollouts(
    rollouts: List[Rollout],
    pad_id: int,
    device: torch.device,
) -> Dict[str, Tensor]:
    """Pad rollouts into right-padded training tensors.

    Post: dict with input_ids (B, L), attention_mask (B, L), and
          response_mask (B, L) — 1.0 exactly on response-token positions
          (targets of the RL objective), 0.0 on prompt/padding.
    """
    length = max(len(r.prompt_ids) + len(r.response_ids) for r in rollouts)
    batch = len(rollouts)
    input_ids = torch.full((batch, length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch, length), dtype=torch.long)
    response_mask = torch.zeros((batch, length), dtype=torch.float32)
    for i, r in enumerate(rollouts):
        seq = r.prompt_ids + r.response_ids
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, : len(seq)] = 1
        start, end = len(r.prompt_ids), len(seq)
        if end > start:
            response_mask[i, start:end] = 1.0
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "response_mask": response_mask.to(device),
    }


def token_logprobs_from_logits(logits: Tensor, input_ids: Tensor, mask: Tensor) -> Tensor:
    """Per-token log π(token) for a causal LM, restricted to `mask` positions.

    Pre:  logits (B, L, V) float32-castable, input_ids (B, L), mask (B, L).
    Post: (B, L) per-token log-probs; position t scores the token AT t
          (conditioned on < t) because of the shift below; padding and
          non-masked positions are 0 so `.sum(-1)` is a clean sequence sum.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    shift_mask = mask[:, 1:].float()
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    gathered = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return gathered * shift_mask


def verifiable_reward(response: str, answer: str) -> float:
    """Default verifiable reward (RLVR, Lambert et al. 2024): 1.0 when the gold
    answer appears in the sampled response, else 0.0. Handles float formatting
    drift (e.g. "3.50" vs "3.5") by trying a numeric comparison first."""
    response_text = str(response).strip()
    answer_text = str(answer).strip()
    if not answer_text:
        return 0.0
    if answer_text in response_text:
        return 1.0
    try:
        if math.isclose(float(answer_text), float(response_text), rel_tol=1e-4):
            return 1.0
    except (ValueError, TypeError):
        pass
    return 0.0


class PromptDataset(Dataset):
    """Prompt (+ optional gold answer) dataset for RL trainers.

    Accepts either a local jsonl (each line: {"prompt": ..., "answer": ...})
    or an HF dataset name; mirrors how the DPO stage loads preference data so
    the RL stages stay consistent with the rest of the pipeline.
    """

    def __init__(
        self,
        source: str,
        prompt_field: str = "prompt",
        answer_field: Optional[str] = "answer",
        num_examples: Optional[int] = None,
        instruction_prefix: str = "",
    ):
        self.items: List[Dict[str, str]] = []
        path = Path(source)
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    prompt = str(record.get(prompt_field, "")).strip()
                    if not prompt:
                        continue
                    answer = str(record.get(answer_field, "")).strip() if answer_field else ""
                    self.items.append(
                        {"prompt": instruction_prefix + prompt, "answer": answer}
                    )
        else:
            from datasets import load_dataset

            raw = load_dataset(source, split="train")
            if num_examples:
                raw = raw.select(range(min(num_examples, len(raw))))
            for record in raw:
                prompt = str(record.get(prompt_field, "")).strip()
                if not prompt:
                    continue
                answer = str(record.get(answer_field, "")).strip() if answer_field else ""
                self.items.append(
                    {"prompt": instruction_prefix + prompt, "answer": answer}
                )
        if num_examples:
            self.items = self.items[:num_examples]
        if not self.items:
            raise ValueError(f"No usable prompts found in {source!r}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        return self.items[idx]

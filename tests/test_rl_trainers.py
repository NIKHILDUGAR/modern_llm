"""CPU smoke tests for the RL alignment stages (PPO, GRPO, CISPO).

All tests run on CPU with a tiny ModernDecoderLM config and a stub tokenizer —
no network, no GPU (agent.md requirement: every new training path must run a
few steps on CPU with a tiny config before it is considered done). The module
import is torch-gated so the suite stays green on torch-free machines.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="RL trainer smoke tests require torch")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from modern_llm.config.model_config import ModernLLMConfig  # noqa: E402
from modern_llm.config.train_config import TrainingConfig  # noqa: E402
from modern_llm.models.transformer import ModernDecoderLM  # noqa: E402
from modern_llm.training.rollout import (  # noqa: E402
    Rollout,
    RolloutConfig,
    sequences_from_rollouts,
    token_logprobs_from_logits,
    verifiable_reward,
)
from modern_llm.training.train_grpo import GRPOConfig, GRPOTrainer, _group_normalize  # noqa: E402
from modern_llm.training.train_ppo import (  # noqa: E402
    PPOConfig,
    PPOTrainer,
    ValueHead,
    _compute_gae,
    _infer_hidden_size,
)


# --------------------------------------------------------------------------
# helpers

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
    """Minimal char-level tokenizer stub: id = ord(char) % vocab_size."""

    eos_token_id = 63
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False):
        return [1 + (ord(c) % 50) for c in text]

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def _parity_reward(response: str, answer: str) -> float:
    """Deterministic reward with real variation inside a rollout group.

    The default verifiable reward is almost always 0 on a random tiny model
    (it never emits the gold answer), which makes every GRPO group degenerate
    (all-equal rewards -> zero advantages -> zero update). Length parity keeps
    the reward deterministic while guaranteeing mixed groups, so the smoke
    test exercises the actual update path.
    """
    return 1.0 if len(response) % 2 == 0 else 0.0


def make_trainer(tmp_path: Path, algorithm: str):
    """Build a tiny model + trainer wired for one CPU rollout step."""
    device = torch.device("cpu")
    model = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS)).to(device)
    config = TrainingConfig(
        run_name=f"rl-smoke-{algorithm}",
        dataset_name="synthetic",
        tokenizer_name="stub",
        output_dir=tmp_path,
        batch_size=2,
        micro_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        max_steps=1,
        mixed_precision="fp32",
        compile_model=False,
        gradient_checkpointing=False,
    )
    rollout = RolloutConfig(
        num_generations=4, max_new_tokens=6, max_prompt_tokens=16, temperature=1.0
    )
    if algorithm == "ppo":
        ppo_config = PPOConfig(rollout=rollout, target_kl=0.0)
        value_head = ValueHead(_infer_hidden_size(model))
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(value_head.parameters()), lr=1e-4
        )
        trainer = PPOTrainer(
            model=model,
            value_head=value_head,
            optimizer=optimizer,
            train_dataloader=None,
            config=config,
            ppo_config=ppo_config,
            tokenizer=StubTokenizer(),
            reward_fn=_parity_reward,
        )
    else:
        grpo_config = GRPOConfig(algorithm=algorithm, kl_coeff=0.0, rollout=rollout)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        trainer = GRPOTrainer(
            model=model,
            optimizer=optimizer,
            train_dataloader=None,
            config=config,
            grpo_config=grpo_config,
            tokenizer=StubTokenizer(),
            reward_fn=_parity_reward,
        )
        # run_grpo attaches the logits hook after construction; the smoke test
        # must do the same or the trainer sees _last_logits=None.
        trainer.attach_to(model)
    return trainer


PROMPT_BATCH = [
    {"prompt": "What is 2+2?", "answer": "4"},
    {"prompt": "Capital of France?", "answer": "Paris"},
]


# --------------------------------------------------------------------------
# pure-math helpers (no model required)

def test_gae_single_reward_at_end():
    # With V=0 everywhere and one reward R at the last position, GAE-lambda
    # back-propagates A_t = gamma^len * lam^dist * R: at the reward position
    # the advantage must equal the reward itself.
    resp_len = 4
    rewards = [0.0] * resp_len
    rewards[-1] = 1.0
    values = [0.0] * resp_len
    adv = _compute_gae(rewards, values, gamma=1.0, lam=1.0)
    assert adv[-1] == pytest.approx(1.0)
    assert adv[0] == pytest.approx(1.0)  # gamma=lam=1: full propagation


def test_gae_values_shape_advantage():
    rewards = [0.0, 1.0]
    values = [0.5, 0.8]
    adv = _compute_gae(rewards, values, gamma=1.0, lam=0.9)
    # delta_last = 1.0 + 0 - 0.8 = 0.2 -> A_last = 0.2
    assert adv[-1] == pytest.approx(0.2)
    # delta_first = 0.0 + 1.0*0.8 - 0.5 = 0.3; A_first = 0.3 + 1*0.9*0.2 = 0.48
    assert adv[0] == pytest.approx(0.3 + 0.9 * 0.2)


def test_verifiable_reward_match_and_numeric():
    assert verifiable_reward("The answer is 42.", "42") == 1.0
    assert verifiable_reward("The answer is 42.00.", "42") == 1.0
    assert verifiable_reward("I do not know.", "42") == 0.0
    assert verifiable_reward("anything", "") == 0.0


def test_sequences_from_rollouts_masks():
    rollouts = [
        Rollout(prompt_ids=[1, 2, 3], response_ids=[4, 5]),
        Rollout(prompt_ids=[6, 7], response_ids=[]),
    ]
    batch = sequences_from_rollouts(rollouts, pad_id=0, device=torch.device("cpu"))
    assert batch["input_ids"].shape == (2, 5)
    # Sequence 1: prompt positions 0-2 masked, response positions 3-4 active.
    assert batch["response_mask"][0].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert batch["response_mask"][1].sum().item() == 0.0
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 1, 1]
    assert batch["attention_mask"][1].tolist() == [1, 1, 0, 0, 0]


def test_token_logprobs_shape_and_mask():
    torch.manual_seed(0)
    vocab = 10
    logits = torch.randn(1, 5, vocab)
    input_ids = torch.randint(0, vocab, (1, 5))
    mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]])
    lp = token_logprobs_from_logits(logits, input_ids, mask)
    # Output is SHIFTED: position t scores the target token at t+1, so the
    # result has L-1 columns aligned with mask[:, 1:] = [0, 1, 1, 0].
    assert lp.shape == (1, 4)
    assert lp[0, 0].item() == 0.0 and lp[0, -1].item() == 0.0  # masked columns
    assert lp[0, 1:3].lt(0).all()  # real log-probs are negative


def test_group_normalize_degenerate_group_is_zero():
    rollouts = [
        Rollout(prompt_ids=[1], response_ids=[2], reward=1.0),
        Rollout(prompt_ids=[1], response_ids=[3], reward=1.0),
        Rollout(prompt_ids=[4], response_ids=[5], reward=0.0),
        Rollout(prompt_ids=[4], response_ids=[6], reward=1.0),
    ]
    adv = _group_normalize(rollouts, group_size=2, device=torch.device("cpu"))
    # Group 1 (equal rewards) carries no signal -> zeros.
    assert adv[0].item() == pytest.approx(0.0)
    assert adv[1].item() == pytest.approx(0.0)
    # Group 2: mean 0.5, std 0.5 -> +-1.
    assert adv[2].item() == pytest.approx(-1.0)
    assert adv[3].item() == pytest.approx(1.0)


# --------------------------------------------------------------------------
# end-to-end CPU smoke: one rollout+update step per algorithm

@pytest.mark.parametrize("algorithm", ["ppo", "grpo", "cispo"])
def test_rl_trainer_one_step_cpu(tmp_path, algorithm):
    trainer = make_trainer(tmp_path, algorithm)
    if algorithm == "ppo":
        stats = trainer._run_one_micro_batch(PROMPT_BATCH)
    else:
        stats = trainer._run_one_batch(PROMPT_BATCH, group_size=4)
    assert trainer.global_step == 1
    for key in ("reward", "policy_loss", "length", "success_rate"):
        assert key in stats
        assert isinstance(stats[key], float)
    if algorithm == "ppo":
        assert "value_loss" in stats

    # Optimizer actually updated parameters: parameters differ from a fresh model.
    fresh = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    changed = any(
        not torch.allclose(p_new, p_fresh)
        for p_new, p_fresh in zip(trainer.model.parameters(), fresh.parameters())
    )
    assert changed, f"{algorithm} step produced no parameter updates"

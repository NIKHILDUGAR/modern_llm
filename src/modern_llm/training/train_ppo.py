"""PPO (RLAIF/RLVR) alignment stage, implemented from scratch in PyTorch.

Follows Schulman et al., 2017 (arXiv:1707.06347) with the standard LLM-RL
decomposition (contextual-bandit view: one reward at the end of the response):
  - Policy: ModernDecoderLM; Critic: a scalar value head over the final
    hidden states, captured with a forward hook on `final_norm` (no model
    code changes; critic shares the policy trunk).
  - GAE(lambda) advantages over response tokens (reward at the last response
    token), clipped surrogate objective, MSE value loss.
  - Optional KL penalty against a frozen reference policy (pi_ref), estimated
    with the low-variance k3 estimator (Schulman, 2020 blog): KL ~ exp(r) - 1 - r.

Rewards default to verifiable outcome matching (RLVR; Lambert et al., 2024,
Tulu 3) so RLAIF needs no reward model to start; a learned reward model can be
plugged in through the `reward_fn` callable.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from modern_llm.config import TrainingConfig
from modern_llm.training.distributed import (
    get_device,
    init_distributed,
    is_main_process,
    seed_everything,
    unwrap_model,
    wrap_ddp,
)
from modern_llm.training.rollout import (
    PromptDataset,
    RolloutConfig,
    Rollout,
    sample_rollouts,
    sequences_from_rollouts,
    token_logprobs_from_logits,
    verifiable_reward,
)
from modern_llm.utils.logging_utils import create_logger


@dataclass
class PPOConfig:
    """PPO-specific hyperparameters (Schulman et al., 2017)."""

    clip_epsilon: float = 0.2          # PPO clipping range epsilon
    gamma: float = 1.0                 # reward discount (bandit view: 1.0)
    lam: float = 0.95                  # GAE lambda
    value_loss_coeff: float = 0.5      # critic loss weight
    ppo_epochs: int = 1                # reuse factor over each rollout batch
    target_kl: float = 0.05            # early-stop threshold per update; 0 = off
    kl_coeff: float = 0.0              # optional pi_ref KL penalty (0 = no ref model)
    rollout: RolloutConfig = None      # filled in __post_init__ if None

    def __post_init__(self) -> None:
        if self.rollout is None:
            self.rollout = RolloutConfig()
        if self.rollout.num_generations < 1:
            raise ValueError("num_generations must be >= 1")
        if not 0.0 < self.clip_epsilon <= 1.0:
            raise ValueError("clip_epsilon must be in (0, 1]")
        if self.kl_coeff < 0.0:
            raise ValueError("kl_coeff must be non-negative")


class ValueHead(nn.Module):
    """Scalar critic over the model's final hidden states (post final-norm).

    Kept as a separate tiny module so the policy checkpoint stays clean. The
    hidden states are captured with a forward hook on `model.final_norm`, so
    NO model code changes are required and the critic shares the policy trunk
    (gradients of the value loss flow back into the transformer, which is the
    standard PPO-with-shared-trunk formulation; the policy checkpoint simply
    does not contain the head). The head's weight is initialized small so GAE
    starts near the reward mean instead of injecting noise through large
    initial values.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.proj.weight, std=1e-2)
        nn.init.zeros_(self.proj.bias)
        self._last_hidden: Optional[Tensor] = None

    def attach_to(self, model: nn.Module) -> None:
        """Register the hidden-state capture hook on the (bare) model."""
        final_norm = getattr(model, "final_norm", None)
        if final_norm is None:
            raise ValueError("Model does not expose `final_norm`; cannot attach value head")
        final_norm.register_forward_hook(self._store_hidden)

    def _store_hidden(self, module, inputs, output) -> None:
        self._last_hidden = output

    def forward(self) -> Tensor:
        if self._last_hidden is None:
            raise RuntimeError(
                "ValueHead.forward called before a policy forward pass captured hidden states"
            )
        hidden = self._last_hidden
        self._last_hidden = None
        return self.proj(hidden).squeeze(-1)


def _infer_hidden_size(model: nn.Module) -> int:
    """d_model from the token embedding (works for every mixer configuration)."""
    embed = getattr(model, "token_embed", None)
    if embed is None:
        raise ValueError("Model does not expose `token_embed`; cannot infer hidden size")
    return int(embed.weight.shape[-1])


def _compute_gae(
    rewards: List[float],
    values: List[float],
    gamma: float,
    lam: float,
) -> List[float]:
    """GAE-lambda advantages for one response (values at each response position).

    The sequence-level reward R is placed on the LAST response position; all
    earlier positions get r_t = 0 (bandit view). V beyond the last position is
    treated as 0 (terminal). Standard backward recursion:
    A_t = delta_t + gamma*lam*A_{t+1}, delta_t = r_t + gamma*V_{t+1} - V_t.
    """
    n = len(values)
    advantages = [0.0] * n
    gae = 0.0
    next_value = 0.0
    for t in reversed(range(n)):
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
        next_value = values[t]
    return advantages


class PPOTrainer:
    """From-scratch PPO trainer over sampled rollouts."""

    def __init__(
        self,
        model: nn.Module,
        value_head: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_dataloader: DataLoader,
        config: TrainingConfig,
        ppo_config: PPOConfig,
        tokenizer,
        reward_fn: Optional[Callable[[str, str], float]] = None,
        reference_model: Optional[nn.Module] = None,
        logger=None,
    ):
        init_distributed()
        if config.seed is not None:
            seed_everything(config.seed)
        if ppo_config.kl_coeff > 0.0 and reference_model is None:
            raise ValueError("kl_coeff > 0 requires a frozen reference model")

        self.model = model
        self.value_head = value_head
        self.optimizer = optimizer
        self.train_dataloader = train_dataloader
        self.config = config
        self.ppo_config = ppo_config
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn or verifiable_reward
        self.reference_model = reference_model
        self.logger = logger or create_logger(f"ppo.{config.run_name}")
        self.device = get_device()
        self.global_step = 0
        self.pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        self._metrics_path = config.output_dir / f"{config.run_name}_metrics.jsonl"
        self._last_logits: Optional[Tensor] = None
        self.attach_to(model)

    # ------------------------------------------------------- logit capture

    def _store_logits(self, module, inputs, output) -> None:
        # Registered on the bare model's lm_head; fires for BOTH the DDP
        # training forward and the bare pi_old forward.
        self._last_logits = output

    def attach_to(self, model: nn.Module) -> None:
        """Attach the value-head hidden-state hook and the logits hook.

        Hooks are registered on the BARE model (never the DDP/compile wrapper)
        so they fire regardless of how the forward is invoked.
        """
        bare = unwrap_model(model)
        value = unwrap_model(self.value_head) if isinstance(self.value_head, nn.Module) else None
        if isinstance(value, ValueHead):
            value.attach_to(bare)
        bare.lm_head.register_forward_hook(self._store_logits)

    # ------------------------------------------------------------- rollout

    def _collect_rollout_batch(self, prompt_batch: List[Dict[str, str]]):
        """Sample rollouts, score them, and build the padded training tensors."""
        cfg = self.ppo_config.rollout
        prompts = [item["prompt"] for item in prompt_batch]
        answers = [item.get("answer", "") for item in prompt_batch]

        rollouts: List[Rollout] = sample_rollouts(
            unwrap_model(self.model), self.tokenizer, prompts, self.device, cfg
        )

        # Score every rollout with the reward function (verifiable by default).
        for i, r in enumerate(rollouts):
            answer = answers[i // cfg.num_generations]
            if not r.response_ids:
                r.reward = 0.0
                continue
            response_text = self.tokenizer.decode(r.response_ids, skip_special_tokens=True)
            r.reward = float(self.reward_fn(response_text, answer))

        batch = sequences_from_rollouts(rollouts, self.pad_id, self.device)
        return rollouts, batch

    def _evaluate_rollouts(self, batch: Dict[str, Tensor], grad: bool):
        """Forward pass returning response-token log-probs and critic values.

        With grad=True this is the training-time forward (through DDP when
        distributed); with grad=False it produces the frozen pi_old quantities
        for the importance ratio via the bare model.
        """
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if grad:
                self.model(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                )
            else:
                unwrap_model(self.model)(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                )
            # The forward hook on `final_norm` captured the trunk output of
            # THIS forward (policy in training mode, or the bare model for the
            # frozen pi_old pass); the critic consumes it here.
            values = self.value_head() if self.value_head is not None else None
        logits = self._last_logits
        self._last_logits = None
        new_logprobs = token_logprobs_from_logits(
            logits, batch["input_ids"], batch["response_mask"]
        )
        return new_logprobs, values

    # -------------------------------------------------------------- update

    def _ppo_update(self, batch, advantages: Tensor, returns: Tensor,
                    old_logprobs: Tensor, ref_logprobs: Optional[Tensor]) -> Dict[str, float]:
        """PPO update over the rollout batch (ppo_epochs passes, early stop on
        approx-KL exceeding 1.5x target — Schulman et al., 2017 §6)."""
        # All token-level tensors are SHIFTED: log-probs position j scores the
        # target token at absolute position j+1, so advantages/returns must be
        # built in (B, L-1) coordinates and the mask aligned as mask[:, 1:]
        # (matching token_logprobs_from_logits).
        mask = batch["response_mask"][:, 1:]
        denom = mask.sum().clamp(min=1.0)

        stats = {"policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0, "n_updates": 0}
        stop_early = False
        for _ in range(self.ppo_config.ppo_epochs):
            if stop_early:
                break
            new_logprobs, new_values = self._evaluate_rollouts(batch, grad=True)

            log_ratio = new_logprobs - old_logprobs
            ratio = log_ratio.exp()
            adv = advantages * mask
            surr1 = ratio * adv
            surr2 = ratio.clamp(
                1.0 - self.ppo_config.clip_epsilon, 1.0 + self.ppo_config.clip_epsilon
            ) * adv
            policy_loss = -(torch.min(surr1, surr2) * mask).sum() / denom

            loss = policy_loss
            value_loss_val = 0.0
            if new_values is not None:
                # Value at shifted position j predicts the return of the target
                # token at j+1, so align V by dropping the LAST column.
                value_loss = ((new_values[:, :-1] - returns) ** 2 * mask).sum() / denom
                loss = loss + self.ppo_config.value_loss_coeff * value_loss
                value_loss_val = float(value_loss.detach().item())

            kl_val = 0.0
            if self.ppo_config.kl_coeff > 0.0 and ref_logprobs is not None:
                log_r = new_logprobs - ref_logprobs
                k3 = (log_r.exp() - 1.0 - log_r)  # low-variance KL estimator
                kl_val = float(((k3 * mask).sum() / denom).item())
                loss = loss + self.ppo_config.kl_coeff * ((k3 * mask).sum() / denom)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.config.max_grad_norm > 0:
                clip_grad_norm_(
                    list(self.model.parameters()) + list(self.value_head.parameters()),
                    self.config.max_grad_norm,
                )
            self.optimizer.step()

            approx_kl = float(
                (((old_logprobs - new_logprobs.detach()) * mask).sum() / denom).item()
            )
            if self.ppo_config.target_kl > 0 and approx_kl > 1.5 * self.ppo_config.target_kl:
                stop_early = True

            stats["policy_loss"] += float(policy_loss.detach().item())
            stats["value_loss"] += value_loss_val
            stats["kl"] += kl_val
            stats["n_updates"] += 1

        n = max(stats.pop("n_updates"), 1)
        stats["policy_loss"] /= n
        stats["value_loss"] /= n
        stats["kl"] /= n
        return stats

    # ---------------------------------------------------------------- loop

    def train(self) -> None:
        """One optimizer step per dataloader batch of prompts."""
        max_steps = self.config.max_steps

        with tqdm(total=max_steps, desc="PPO", unit="step", disable=not is_main_process()) as pbar:
            epoch = 0
            while self.global_step < max_steps:
                sampler = getattr(self.train_dataloader, "sampler", None)
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)
                for prompt_batch in self.train_dataloader:
                    stats = self._run_one_micro_batch(prompt_batch)
                    if is_main_process():
                        self._record_metrics({"phase": "train", "step": self.global_step, **stats})
                        self.logger.info(
                            "step=%d reward=%.3f policy_loss=%.4f value_loss=%.4f len=%.1f success=%.2f",
                            self.global_step, stats["reward"], stats["policy_loss"],
                            stats["value_loss"], stats["length"], stats["success_rate"],
                        )
                    pbar.update(1)
                    pbar.set_postfix(reward=f"{stats['reward']:.2f}", acc=f"{stats['success_rate']:.2f}")
                    if self.global_step >= max_steps:
                        break
                if self.global_step >= max_steps:
                    break
                epoch += 1

    def _run_one_micro_batch(self, prompt_batch) -> Dict[str, float]:
        """Rollout + GAE + PPO update for one batch of prompts."""
        if isinstance(prompt_batch, dict):
            keys = list(prompt_batch.keys())
            prompt_batch = [
                {k: prompt_batch[k][i] for k in keys}
                for i in range(len(next(iter(prompt_batch.values()))))
            ]
        rollouts, batch = self._collect_rollout_batch(prompt_batch)
        response_mask = batch["response_mask"]

        # Frozen pi_old quantities (no grad): old log-probs + values.
        old_logprobs, values = self._evaluate_rollouts(batch, grad=False)

        # Optional pi_ref log-probs (KL penalty against the SFT anchor).
        ref_logprobs = None
        if self.ppo_config.kl_coeff > 0.0 and self.reference_model is not None:
            with torch.no_grad():
                ref_out = self.reference_model(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                )
                ref_logprobs = token_logprobs_from_logits(
                    ref_out["logits"], batch["input_ids"], response_mask
                )

        # Sequence rewards -> per-token reward vectors (reward on last response token).
        rewards_per_seq = [r.reward for r in rollouts]
        adv_rows: List[Tensor] = []
        ret_rows: List[Tensor] = []
        value_rows = values.detach().cpu() if values is not None else None

        for i, r in enumerate(rollouts):
            start = len(r.prompt_ids)
            resp_len = len(r.response_ids)
            token_rewards = [0.0] * resp_len
            if resp_len > 0:
                token_rewards[-1] = rewards_per_seq[i]
            v = value_rows[i, start:start + resp_len].tolist() if value_rows is not None else [0.0] * resp_len
            adv = _compute_gae(token_rewards, v, self.ppo_config.gamma, self.ppo_config.lam)
            ret = [a + vi for a, vi in zip(adv, v)]
            # SHIFTED coordinates: shifted index j holds the advantage of the
            # target token at absolute position j+1, so a response starting at
            # absolute position `start` fills [start-1, start-1+resp_len).
            full_adv = torch.zeros(response_mask.shape[1] - 1)
            full_ret = torch.zeros(response_mask.shape[1] - 1)
            full_adv[start - 1:start - 1 + resp_len] = torch.tensor(adv, dtype=torch.float32)
            full_ret[start - 1:start - 1 + resp_len] = torch.tensor(ret, dtype=torch.float32)
            adv_rows.append(full_adv)
            ret_rows.append(full_ret)

        advantages = torch.stack(adv_rows).to(self.device)
        returns = torch.stack(ret_rows).to(self.device)
        # GRPO-style advantage standardization (Shao et al., 2024) for update
        # stability; a degenerate (all-equal) reward batch is left untouched.
        adv_valid = advantages[batch["response_mask"][:, 1:].bool()]
        if adv_valid.numel() > 1 and adv_valid.std() > 1e-6:
            advantages = (advantages - adv_valid.mean()) / (adv_valid.std() + 1e-8)

        stats = self._ppo_update(batch, advantages, returns, old_logprobs, ref_logprobs)
        self.global_step += 1

        success_rate = sum(1.0 for r in rollouts if r.reward > 0.5) / max(len(rollouts), 1)
        length = sum(len(r.response_ids) for r in rollouts) / max(len(rollouts), 1)
        return {
            "reward": sum(rewards_per_seq) / max(len(rollouts), 1),
            "policy_loss": stats["policy_loss"],
            "value_loss": stats["value_loss"],
            "kl": stats["kl"],
            "length": length,
            "success_rate": success_rate,
        }

    def _record_metrics(self, metrics: Dict[str, float]) -> None:
        with self._metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, sort_keys=True) + "\n")


def run_ppo(
    sft_checkpoint: Path,
    train_config: TrainingConfig,
    ppo_config: PPOConfig,
    prompt_source: str,
    tokenizer_name: str = "Xenova/text-embedding-ada-002",
    num_examples: Optional[int] = None,
) -> Path:
    """Run PPO alignment on an SFT model; returns the final checkpoint path."""
    from transformers import AutoTokenizer

    from modern_llm.training.train_dpo import load_model_from_checkpoint

    init_distributed()
    device = get_device()

    if is_main_process():
        print(f"Loading SFT model from {sft_checkpoint}")
    model, model_config = load_model_from_checkpoint(sft_checkpoint, device)
    if is_main_process():
        print(f"Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # DDP: two backward graphs per step (policy + value head), so static_graph
    # must stay off (same reasoning as the DPO stage).
    model = wrap_ddp(model, static_graph=False)
    value_head = wrap_ddp(ValueHead(_infer_hidden_size(unwrap_model(model))), static_graph=False)
    value_head.to(device)

    if is_main_process():
        print(f"Loading prompt dataset: {prompt_source}")
    dataset = PromptDataset(prompt_source, num_examples=num_examples, instruction_prefix="Question: ")
    if is_main_process():
        print(f"Prompts: {len(dataset)}")
    dataloader = DataLoader(dataset, batch_size=max(train_config.batch_size, 1), shuffle=True, num_workers=0)

    params = list(model.parameters()) + list(value_head.parameters())
    optimizer = AdamW(
        params,
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
        betas=(0.9, 0.95),
    )

    trainer = PPOTrainer(
        model=model,
        value_head=value_head,
        optimizer=optimizer,
        train_dataloader=dataloader,
        config=train_config,
        ppo_config=ppo_config,
        tokenizer=tokenizer,
    )
    if is_main_process():
        print(
            f"Starting PPO for {train_config.max_steps} steps "
            f"(clip={ppo_config.clip_epsilon}, lam={ppo_config.lam}, G={ppo_config.rollout.num_generations})"
        )
    trainer.train()

    final_ckpt = train_config.output_dir / f"{train_config.run_name}_final.pt"
    if is_main_process():
        print(f"PPO complete. Final checkpoint: {final_ckpt}")
    return final_ckpt


def main() -> None:
    """CLI entrypoint for PPO training."""
    parser = argparse.ArgumentParser(description="PPO (RLAIF/RLVR) training")
    parser.add_argument("--sft-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=str, default=None, help="Pipeline config preset or JSON path")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Prompt dataset (jsonl path or HF name) with prompt/answer fields")
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--value-loss-coeff", type=float, default=0.5)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--kl-coeff", type=float, default=0.0,
                        help="Optional KL penalty vs frozen SFT reference")
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/runs"))
    parser.add_argument("--run-name", type=str, default="ppo")
    parser.add_argument("--num-examples", type=int, default=None)
    args = parser.parse_args()

    if args.config:
        if Path(args.config).exists():
            from modern_llm.config import PipelineConfig

            pipeline_config = PipelineConfig.load(args.config)
            train_config = pipeline_config.get_dpo_config()
        else:
            from modern_llm.config import get_pipeline_preset

            pipeline_config = get_pipeline_preset(args.config)
            train_config = pipeline_config.get_dpo_config()
    else:
        from modern_llm.training.distributed import scale_grad_accum_for_world_size

        train_config = TrainingConfig(
            run_name=args.run_name,
            dataset_name=args.dataset,
            tokenizer_name="Xenova/text-embedding-ada-002",
            output_dir=args.output_dir / args.run_name,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            gradient_accumulation_steps=scale_grad_accum_for_world_size(
                args.batch_size, args.micro_batch_size
            ),
            learning_rate=args.lr,
            max_steps=args.max_steps,
            warmup_steps=20,
        )

    ppo_config = PPOConfig(
        clip_epsilon=args.clip_epsilon,
        lam=args.lam,
        value_loss_coeff=args.value_loss_coeff,
        ppo_epochs=args.ppo_epochs,
        kl_coeff=args.kl_coeff,
        rollout=RolloutConfig(
            num_generations=args.num_generations,
            max_new_tokens=args.max_new_tokens,
        ),
    )
    run_ppo(
        sft_checkpoint=args.sft_checkpoint,
        train_config=train_config,
        ppo_config=ppo_config,
        prompt_source=args.dataset,
        num_examples=args.num_examples,
    )


if __name__ == "__main__":
    main()

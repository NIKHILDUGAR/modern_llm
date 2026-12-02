"""GRPO and CISPO RL stages (verifiable-reward, value-free policy optimization).

Both algorithms share the GRPO rollout protocol (Shao et al., 2024,
arXiv:2402.03300, DeepSeekMath): sample G completions per prompt, score them
with a (verifiable) reward, and use group-normalized advantages
A_i = (r_i - mean_group) / (std_group + eps) — no critic/value model is needed.

Two update rules are implemented (select with --algorithm):

- "grpo"  — PPO-style clipped surrogate on the group-normalized advantage,
  plus the GRPO KL penalty against the frozen reference policy (per-token k3
  estimator, Schulman 2020 blog). Default KL coefficient follows the
  DeepSeekMath recipe (0.04).

- "cispo" — Clipped Importance Sampling Policy Optimization (MiniMax-M1,
  arXiv:2506.13585). Unlike PPO/GRPO, CISPO keeps the importance-sampling
  weight itself (clipped to [1-eps, 1+eps]) as a constant multiplier of the
  policy gradient, so early/truncated low-probability tokens still receive
  gradient — the paper reports this materially helps long-CoT RL where PPO's
  min(ratio*A, clipped*A) drops those tokens. Implemented as
  L = -mean( clamp(ratio, 1-eps, 1+eps).detach() * ratio * A ), which equals
  the clipped-IS-weight loss with gradient flowing through `ratio` only.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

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

ALGORITHMS = ("grpo", "cispo")


@dataclass
class GRPOConfig:
    """Hyperparameters for the GRPO / CISPO update rules."""

    algorithm: str = "grpo"            # "grpo" | "cispo"
    clip_epsilon: float = 0.2          # importance-weight clip range
    kl_coeff: float = 0.04             # GRPO KL penalty vs pi_ref (DeepSeekMath); 0 = off
    max_length: int = 512              # prompt + response cap (informational)
    rollout: RolloutConfig = None      # filled in __post_init__ if None

    def __post_init__(self) -> None:
        if self.rollout is None:
            self.rollout = RolloutConfig()
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}, received {self.algorithm!r}")
        if not 0.0 < self.clip_epsilon <= 1.0:
            raise ValueError("clip_epsilon must be in (0, 1]")
        if self.kl_coeff < 0.0:
            raise ValueError("kl_coeff must be non-negative")
        if self.rollout.num_generations < 2:
            # Group normalization needs >= 2 members to have a meaningful std.
            raise ValueError("GRPO/CISPO need num_generations >= 2 for group normalization")


def _group_normalize(rollouts: List[Rollout], group_size: int, device: torch.device) -> Tensor:
    """Per-prompt group-normalized sequence advantages (GRPO, Shao et al. 2024).

    For each group of `group_size` rollouts of the SAME prompt:
        A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
    Degenerate groups (all rewards equal, std ~ 0) get A_i = 0 — the group
    carries no preference signal, so the batch must not invent one.

    Post: (N,) float tensor aligned with the rollout order.
    """
    rewards = torch.tensor([r.reward for r in rollouts], dtype=torch.float32)
    groups = rewards.view(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    std = groups.std(dim=1, keepdim=True, correction=0)
    normalized = (groups - mean) / (std + 1e-8)
    # Zero out degenerate groups where every rollout scored the same.
    degenerate = std.squeeze(-1) < 1e-6
    normalized[degenerate] = 0.0
    return normalized.view(-1).to(device)


class GRPOTrainer:
    """GRPO / CISPO trainer over sampled rollouts (no critic)."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_dataloader: DataLoader,
        config: TrainingConfig,
        grpo_config: GRPOConfig,
        tokenizer,
        reward_fn=None,
        reference_model: Optional[nn.Module] = None,
        logger=None,
    ):
        init_distributed()
        if config.seed is not None:
            seed_everything(config.seed)
        if grpo_config.kl_coeff > 0.0 and reference_model is None:
            raise ValueError("kl_coeff > 0 requires a frozen reference model")

        self.model = model
        self.optimizer = optimizer
        self.train_dataloader = train_dataloader
        self.config = config
        self.grpo_config = grpo_config
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn or verifiable_reward
        self.reference_model = reference_model
        self.logger = logger or create_logger(f"{grpo_config.algorithm}.{config.run_name}")
        self.device = get_device()
        self.global_step = 0
        self.pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        self._metrics_path = config.output_dir / f"{config.run_name}_metrics.jsonl"
        self._last_logits: Optional[Tensor] = None

    # -------------------------------------------------------- hook capture

    def _store_logits(self, module, inputs, output) -> None:
        self._last_logits = output

    def attach_to(self, model: nn.Module) -> None:
        """Capture lm_head logits on the BARE model so the hook fires for both
        the DDP training forward and any bare forward."""
        unwrap_model(model).lm_head.register_forward_hook(self._store_logits)

    def _forward_logprobs(self, batch: Dict[str, Tensor], grad: bool) -> Tensor:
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
            logits = self._last_logits
            self._last_logits = None
        return token_logprobs_from_logits(logits, batch["input_ids"], batch["response_mask"])

    # ------------------------------------------------------------- update

    def _update(self, batch: Dict[str, Tensor], advantages: Tensor,
                old_logprobs: Tensor, ref_logprobs: Optional[Tensor]) -> Dict[str, float]:
        """One update pass under the selected algorithm's objective.

        adv layout: per-token advantage = group-normalized SEQUENCE advantage
        broadcast over that sequence's response tokens.
        """
        cfg = self.grpo_config
        # SHIFTED alignment: log-probs position j scores the target token at
        # absolute position j+1, so the mask/advantage axis is mask[:, 1:]
        # (length L-1), matching token_logprobs_from_logits.
        mask = batch["response_mask"][:, 1:]
        denom = mask.sum().clamp(min=1.0)

        new_logprobs = self._forward_logprobs(batch, grad=True)
        log_ratio = new_logprobs - old_logprobs
        ratio = log_ratio.exp()
        adv = advantages.unsqueeze(-1).expand(-1, mask.shape[1]) * mask

        if cfg.algorithm == "grpo":
            # GRPO: clipped surrogate on the group-normalized advantage.
            surr1 = ratio * adv
            surr2 = ratio.clamp(1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon) * adv
            policy_loss = -(torch.min(surr1, surr2) * mask).sum() / denom
        else:
            # CISPO (MiniMax-M1, arXiv:2506.13585): the CLIPPED importance
            # weight acts as a constant multiplier of the policy gradient —
            # implemented via detach() on the clip so forward value is the
            # clipped weight while the gradient flows through `ratio` alone.
            isw = ratio.clamp(1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon)
            policy_loss = -((isw.detach() * ratio) * adv * mask).sum() / denom

        loss = policy_loss
        kl_val = 0.0
        if cfg.kl_coeff > 0.0 and ref_logprobs is not None:
            log_r = new_logprobs - ref_logprobs
            k3 = log_r.exp() - 1.0 - log_r
            kl_val = float(((k3 * mask).sum() / denom).item())
            loss = loss + cfg.kl_coeff * ((k3 * mask).sum() / denom)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.config.max_grad_norm > 0:
            clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        self.optimizer.step()

        approx_kl = float((((old_logprobs - new_logprobs.detach()) * mask).sum() / denom).item())
        return {"policy_loss": float(policy_loss.detach().item()), "kl": kl_val + approx_kl}

    # ---------------------------------------------------------------- loop

    def train(self) -> None:
        max_steps = self.config.max_steps
        group_size = self.grpo_config.rollout.num_generations

        with tqdm(total=max_steps, desc=self.grpo_config.algorithm.upper(),
                  unit="step", disable=not is_main_process()) as pbar:
            epoch = 0
            while self.global_step < max_steps:
                sampler = getattr(self.train_dataloader, "sampler", None)
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)
                for prompt_batch in self.train_dataloader:
                    stats = self._run_one_batch(prompt_batch, group_size)
                    if is_main_process():
                        self._record_metrics({"phase": "train", "step": self.global_step, **stats})
                        self.logger.info(
                            "step=%d reward=%.3f policy_loss=%.4f kl=%.4f len=%.1f success=%.2f",
                            self.global_step, stats["reward"], stats["policy_loss"],
                            stats["kl"], stats["length"], stats["success_rate"],
                        )
                    pbar.update(1)
                    pbar.set_postfix(reward=f"{stats['reward']:.2f}", acc=f"{stats['success_rate']:.2f}")
                    if self.global_step >= max_steps:
                        break
                if self.global_step >= max_steps:
                    break
                epoch += 1

    def _run_one_batch(self, prompt_batch, group_size: int) -> Dict[str, float]:
        if isinstance(prompt_batch, dict):
            keys = list(prompt_batch.keys())
            prompt_batch = [
                {k: prompt_batch[k][i] for k in keys}
                for i in range(len(next(iter(prompt_batch.values()))))
            ]
        cfg = self.grpo_config.rollout
        prompts = [item["prompt"] for item in prompt_batch]
        answers = [item.get("answer", "") for item in prompt_batch]

        rollouts: List[Rollout] = sample_rollouts(
            unwrap_model(self.model), self.tokenizer, prompts, self.device, cfg
        )
        for i, r in enumerate(rollouts):
            answer = answers[i // group_size]
            if not r.response_ids:
                r.reward = 0.0
                continue
            response_text = self.tokenizer.decode(r.response_ids, skip_special_tokens=True)
            r.reward = float(self.reward_fn(response_text, answer))

        batch = sequences_from_rollouts(rollouts, self.pad_id, self.device)
        response_mask = batch["response_mask"]

        old_logprobs = self._forward_logprobs(batch, grad=False)

        ref_logprobs = None
        if self.grpo_config.kl_coeff > 0.0 and self.reference_model is not None:
            with torch.no_grad():
                ref_out = self.reference_model(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                )
                ref_logprobs = token_logprobs_from_logits(
                    ref_out["logits"], batch["input_ids"], response_mask
                )

        advantages = _group_normalize(rollouts, group_size, self.device)
        stats = self._update(batch, advantages, old_logprobs, ref_logprobs)
        self.global_step += 1

        return {
            "reward": sum(r.reward for r in rollouts) / max(len(rollouts), 1),
            "policy_loss": stats["policy_loss"],
            "kl": stats["kl"],
            "length": sum(len(r.response_ids) for r in rollouts) / max(len(rollouts), 1),
            "success_rate": sum(1.0 for r in rollouts if r.reward > 0.5) / max(len(rollouts), 1),
        }

    def _record_metrics(self, metrics: Dict[str, float]) -> None:
        with self._metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, sort_keys=True) + "\n")


def run_grpo(
    sft_checkpoint: Path,
    train_config: TrainingConfig,
    grpo_config: GRPOConfig,
    prompt_source: str,
    tokenizer_name: str = "Xenova/text-embedding-ada-002",
    num_examples: Optional[int] = None,
) -> Path:
    """Run GRPO or CISPO alignment on an SFT model; returns the final path."""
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

    # GRPO KL anchor: frozen reference policy = the initial SFT policy
    # (snapshot BEFORE any training updates, mirroring the DPO stage).
    reference_model = None
    if grpo_config.kl_coeff > 0.0:
        reference_model = copy.deepcopy(model)
        reference_model.eval()
        for p in reference_model.parameters():
            p.requires_grad_(False)
        if is_main_process():
            print("[GRPO] reference policy initialised (frozen copy of the SFT policy)")

    model = wrap_ddp(model, static_graph=False)

    if is_main_process():
        print(f"Loading prompt dataset: {prompt_source}")
    dataset = PromptDataset(prompt_source, num_examples=num_examples, instruction_prefix="Question: ")
    if is_main_process():
        print(f"Prompts: {len(dataset)}")
    dataloader = DataLoader(dataset, batch_size=max(train_config.batch_size, 1), shuffle=True, num_workers=0)

    optimizer = AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
        betas=(0.9, 0.95),
    )

    trainer = GRPOTrainer(
        model=model,
        optimizer=optimizer,
        train_dataloader=dataloader,
        config=train_config,
        grpo_config=grpo_config,
        tokenizer=tokenizer,
        reference_model=reference_model,
    )
    trainer.attach_to(model)

    if is_main_process():
        print(
            f"Starting {grpo_config.algorithm.upper()} for {train_config.max_steps} steps "
            f"(clip={grpo_config.clip_epsilon}, kl_coeff={grpo_config.kl_coeff}, "
            f"G={grpo_config.rollout.num_generations})"
        )
    trainer.train()

    final_ckpt = train_config.output_dir / f"{train_config.run_name}_final.pt"
    if is_main_process():
        print(f"{grpo_config.algorithm.upper()} complete. Final checkpoint: {final_ckpt}")
    return final_ckpt


def main() -> None:
    """CLI entrypoint for GRPO / CISPO training."""
    parser = argparse.ArgumentParser(description="GRPO / CISPO (RLVR) training")
    parser.add_argument("--sft-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=str, default=None, help="Pipeline config preset or JSON path")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Prompt dataset (jsonl path or HF name) with prompt/answer fields")
    parser.add_argument("--algorithm", type=str, default="grpo", choices=list(ALGORITHMS))
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--kl-coeff", type=float, default=0.04)
    parser.add_argument("--num-generations", type=int, default=8,
                        help="Group size G (>= 2 required for group normalization)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/runs"))
    parser.add_argument("--run-name", type=str, default="grpo")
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

    grpo_config = GRPOConfig(
        algorithm=args.algorithm,
        clip_epsilon=args.clip_epsilon,
        kl_coeff=args.kl_coeff,
        rollout=RolloutConfig(
            num_generations=args.num_generations,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        ),
    )
    run_grpo(
        sft_checkpoint=args.sft_checkpoint,
        train_config=train_config,
        grpo_config=grpo_config,
        prompt_source=args.dataset,
        num_examples=args.num_examples,
    )


if __name__ == "__main__":
    main()

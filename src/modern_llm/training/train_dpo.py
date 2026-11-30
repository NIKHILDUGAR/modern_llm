"""Direct Preference Optimization stage (Rafailov et al., 2023).

Takes an SFT checkpoint and further aligns it using pairwise preference data.
The model learns to prefer chosen responses over rejected ones.

REVIEW FIX (maths): this stage previously did not implement DPO correctly.
Three problems were present and are fixed here (each annotated inline):
  1. There was NO reference model. The loss compared raw policy log-probs of
     chosen vs rejected, with the rejected branch computed under no_grad from
     the *current* policy. Gradients therefore flowed only through the chosen
     branch, reducing the objective to unweighted SFT on chosen responses —
     not DPO (see dpo_loss.py for the corrected objective).
  2. Sequence log-probs were summed over prompt + response tokens. The DPO
     objective sums log πθ(y|x) over RESPONSE tokens only; including the
     prompt dilutes the preference signal with tokens that are identical for
     both branches.
  3. `DPOConfig.label_smoothing` existed but was never wired into the loss.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import nn, Tensor
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from modern_llm.alignment.dpo_loss import dpo_loss
from modern_llm.config import ModernLLMConfig, PipelineConfig, TrainingConfig
from modern_llm.data.preference_datasets import PreferenceDatasetConfig, load_preference_dataset
from modern_llm.models.transformer import ModernDecoderLM
from modern_llm.quantization import (
    get_quantization_payload,
    prepare_model_for_quantization,
    set_quantization_step,
)
from modern_llm.training.distributed import (
    barrier,
    get_device,
    init_distributed,
    is_distributed,
    is_main_process,
    main_process_first,
    maybe_distributed_sampler,
    scale_grad_accum_for_world_size,
    seed_everything,
    unwrap_model,
    wrap_ddp,
)
from modern_llm.utils.checkpointing import load_checkpoint, save_checkpoint
from modern_llm.utils.logging_utils import create_logger
from modern_llm.utils.paths import apply_env_defaults

apply_env_defaults()


@dataclass
class DPOConfig:
    """DPO-specific hyperparameters.

    FIX (review): `label_smoothing` is now actually consumed by `dpo_loss`
    (smoothed DPO, ε ∈ [0, 0.5)); previously the field existed but was never
    used anywhere.
    """

    beta: float = 0.1  # Temperature parameter
    max_length: int = 512  # Max tokens per response
    label_smoothing: float = 0.0


class PreferenceDataset(Dataset):
    """Dataset that tokenizes preference pairs for DPO training.

    FIX (review): prompt and response are now tokenized SEPARATELY and
    concatenated, and each example records `*_response_start` (the token index
    where the response begins). Tokenizing the concatenated "prompt\nresponse"
    string as one unit (the old approach) makes it impossible to know exactly
    which tokens belong to the response, because BPE merges can cross the
    prompt/response boundary; separate tokenization gives an exact boundary so
    the trainer can sum log-probs over response tokens only, as the DPO
    objective requires.
    """

    def __init__(
        self,
        config: PreferenceDatasetConfig,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
        num_examples: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        raw_dataset = load_preference_dataset(config)
        if num_examples:
            raw_dataset = raw_dataset.select(range(min(num_examples, len(raw_dataset))))

        self.examples = []
        for item in raw_dataset:
            processed = self._process_item(item, config)
            if processed:
                self.examples.append(processed)

    @staticmethod
    def _chat_messages_to_text(messages: list, response_only: bool) -> str:
        """Convert chat messages to text for DPO chosen/rejected fields."""
        if response_only:
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    return str(msg.get("content", "")).strip()

        parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                parts.append(str(msg))
                continue
            role = str(msg.get("role", "user")).capitalize()
            content = str(msg.get("content", "")).strip()
            if content:
                parts.append(f"{role}: {content}")
        return "\n".join(parts).strip()

    @classmethod
    def _coerce_text(cls, value, response_only: bool = False) -> str:
        """Normalize preference fields that may be strings or chat-message lists."""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            return cls._chat_messages_to_text(value, response_only=response_only)
        if value is None:
            return ""
        return str(value).strip()

    def _process_item(self, item: dict, config: PreferenceDatasetConfig) -> Optional[dict]:
        """Tokenize a single preference pair with an exact response boundary."""
        # Try to get prompt from config field, or fall back to "prompt" key if it exists
        if config.prompt_field and config.prompt_field in item:
            prompt = self._coerce_text(item[config.prompt_field])
        elif "prompt" in item:
            prompt = self._coerce_text(item["prompt"])
        else:
            prompt = ""

        # Get chosen/rejected (may be processed from original dataset format)
        response_only = bool(prompt)
        chosen = self._coerce_text(
            item.get("chosen", item.get(config.chosen_field, "")),
            response_only=response_only,
        )
        rejected = self._coerce_text(
            item.get("rejected", item.get(config.rejected_field, "")),
            response_only=response_only,
        )

        if not chosen or not rejected:
            return None

        # FIX (review): tokenize prompt and each response separately so the
        # response token range is exact (see class docstring). `add_special_tokens=False`
        # keeps the concatenation faithful — the model is causal so no explicit
        # BOS is required, and both branches share the identical prompt prefix.
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False) if prompt else []
        chosen_ids = self.tokenizer.encode(chosen, add_special_tokens=False)
        rejected_ids = self.tokenizer.encode(rejected, add_special_tokens=False)

        # Drop examples whose prompt alone cannot leave room for at least one
        # response token; truncating the prompt would silently change the
        # conditioning text shared by both branches.
        if len(prompt_ids) > self.max_length - 1:
            return None

        response_budget = self.max_length - len(prompt_ids)
        chosen_ids = chosen_ids[:response_budget]
        rejected_ids = rejected_ids[:response_budget]
        if not chosen_ids or not rejected_ids:
            return None

        def _pad(ids: list) -> tuple[Tensor, Tensor]:
            ids = list(ids)
            real_len = len(ids)
            mask = [1] * real_len + [0] * (self.max_length - real_len)
            padded = ids + [self.tokenizer.pad_token_id] * (self.max_length - real_len)
            return torch.tensor(padded, dtype=torch.long), torch.tensor(mask, dtype=torch.long)

        chosen_input_ids, chosen_attention_mask = _pad(prompt_ids + chosen_ids)
        rejected_input_ids, rejected_attention_mask = _pad(prompt_ids + rejected_ids)

        return {
            "chosen_input_ids": chosen_input_ids,
            "chosen_attention_mask": chosen_attention_mask,
            "rejected_input_ids": rejected_input_ids,
            "rejected_attention_mask": rejected_attention_mask,
            # FIX (review): response start index shared by both branches (the
            # prompt is identical), consumed by the log-prob response mask.
            "chosen_response_start": torch.tensor(len(prompt_ids), dtype=torch.long),
            "rejected_response_start": torch.tensor(len(prompt_ids), dtype=torch.long),
        }

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


def collate_preference_batch(batch: list[dict]) -> dict:
    """Collate function for preference pairs."""
    collated = {
        "chosen_input_ids": torch.stack([x["chosen_input_ids"] for x in batch]),
        "chosen_attention_mask": torch.stack([x["chosen_attention_mask"] for x in batch]),
        "rejected_input_ids": torch.stack([x["rejected_input_ids"] for x in batch]),
        "rejected_attention_mask": torch.stack([x["rejected_attention_mask"] for x in batch]),
    }
    # FIX (review): propagate the response boundaries when present so the
    # trainer can restrict the DPO log-prob sums to response tokens.
    if "chosen_response_start" in batch[0]:
        collated["chosen_response_start"] = torch.stack([x["chosen_response_start"] for x in batch])
        collated["rejected_response_start"] = torch.stack([x["rejected_response_start"] for x in batch])
    return collated


def _sequence_logprobs_from_logits(
    logits: Tensor,
    input_ids: Tensor,
    attention_mask: Tensor,
    response_starts: Optional[Tensor] = None,
) -> Tensor:
    """Differentiable per-sequence log-prob sums for a causal LM.

    Pre: logits (B, L, V), input_ids/attention_mask (B, L), optional
         response_starts (B,) int tensor of first response token indices.
    Post: returns (B,) summed log-probs (over response tokens only when
          response_starts is provided).

    FIX (review): log-softmax is computed in float32 even under autocast —
    bf16 log-softmax has ~2-3 decimal digits of precision and the DPO margin
    is a DIFFERENCE of long sequences of log-probs, where bf16 rounding noise
    was comparable to the signal. The float cast matches the reference DPO
    implementation and only affects the precision of the reduction (grads are
    still propagated correctly through the cast).
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = attention_mask[:, 1:].contiguous()

    log_probs = torch.log_softmax(shift_logits.float(), dim=-1)
    token_log_probs = torch.gather(
        log_probs, dim=-1, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)

    # Mask padding positions.
    token_log_probs = token_log_probs * shift_mask.float()

    if response_starts is not None:
        # FIX (review): restrict the sum to RESPONSE tokens (DPO defines
        # log πθ(y|x) as a sum over y only). token_log_probs[:, j] scores the
        # target token at absolute position j+1, so a token at position p is
        # kept iff p >= response_start.
        positions = torch.arange(
            1, input_ids.size(1), device=input_ids.device
        ).unsqueeze(0)
        keep = (positions >= response_starts.unsqueeze(1)).float()
        token_log_probs = token_log_probs * keep

    return token_log_probs.sum(dim=-1)


def compute_sequence_logprobs(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor,
    response_starts: Optional[Tensor] = None,
) -> Tensor:
    """Compute summed sequence log-probs under `torch.no_grad()`.

    Kept as a public helper (unchanged external contract apart from the new
    optional `response_starts` argument); the differentiable core lives in
    `_sequence_logprobs_from_logits` so the policy branches can reuse the
    exact same maths WITH gradients.
    """
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs["logits"] if isinstance(outputs, dict) else outputs
    return _sequence_logprobs_from_logits(logits, input_ids, attention_mask, response_starts)


class DPOTrainer:
    """Trainer specifically for DPO alignment.

    FIX (review): now maintains a FROZEN reference model (a copy of the initial
    SFT policy) and computes reference log-probs for both branches, as required
    by the DPO objective (Rafailov et al., 2023). Both policy branches are run
    WITH gradients so the chosen margin can go up AND the rejected margin can
    go down relative to the reference, which is what the KL-anchored objective
    is defined over.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_dataloader: DataLoader,
        config: TrainingConfig,
        dpo_config: DPOConfig,
        eval_dataloader: Optional[DataLoader] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        reference_model: Optional[nn.Module] = None,
    ):
        # Bring up DDP first so device + seed are correct.
        init_distributed()
        if config.seed is not None:
            seed_everything(config.seed)

        self.optimizer = optimizer
        self.train_dataloader = train_dataloader
        self.config = config
        self.dpo_config = dpo_config
        self.eval_dataloader = eval_dataloader
        self.lr_scheduler = lr_scheduler

        self.device = get_device()
        model.to(self.device)
        # NOTE: wrap_ddp returns the bare model when WORLD_SIZE<=1.
        # FIX (review): static_graph is disabled for DPO. DDP's static-graph
        # mode assumes exactly one forward/backward pair per iteration with an
        # unchanged autograd graph; the DPO step performs TWO policy forwards
        # (chosen + rejected) before a single backward, which static_graph
        # cannot represent and would mis-reduce or hang under WORLD_SIZE>1.
        self.model = wrap_ddp(model, static_graph=False)

        # FIX (review): frozen reference model π_ref (DPO Eq. 2). It is a deep
        # copy of the initial SFT policy, put in eval mode with gradients
        # disabled, and is never updated by the optimizer. If the caller
        # (run_dpo) does not supply one — e.g. tests or legacy callers — we
        # snapshot the policy as passed in here. Note: run_dpo snapshots the
        # reference BEFORE quantization wrapping, so π_ref always stays the
        # dense SFT model even when the policy trains in low-bit mode.
        if reference_model is None:
            reference_model = copy.deepcopy(model)
        self.reference_model = reference_model.to(self.device)
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad_(False)
        if is_main_process():
            print(
                "[DPO] reference model initialised (frozen copy of the SFT policy, "
                "never updated by the optimizer)"
            )

        self.logger = create_logger(f"dpo.{config.run_name}")
        self.use_amp = config.mixed_precision in {"fp16", "bf16"} and self.device.type == "cuda"
        self.scaler = GradScaler() if config.mixed_precision == "fp16" else None

        self.global_step = 0
        self.micro_step = 0
        self._metric_loss_sum = 0.0
        self._metric_correct = 0.0
        self._metric_count = 0.0

    def train(self) -> None:
        """Run DPO training loop."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        accumulation_steps = self.config.gradient_accumulation_steps
        max_steps = self.config.max_steps

        epoch = 0
        with tqdm(
            total=max_steps,
            desc="DPO Training",
            unit="step",
            disable=not is_main_process(),
        ) as pbar:
            while self.global_step < max_steps:
                # Reshuffle DistributedSampler each epoch.
                sampler = getattr(self.train_dataloader, "sampler", None)
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)

                for batch in self.train_dataloader:
                    loss, metrics, step_completed = self._training_step(batch, accumulation_steps)

                    if step_completed:
                        pbar.update(1)
                        pbar.set_postfix(loss=f"{loss:.4f}", acc=f"{metrics['accuracy']:.2%}")

                        if (
                            self.config.log_every > 0
                            and self.global_step % self.config.log_every == 0
                            and is_main_process()
                        ):
                            self.logger.info(
                                "step=%d loss=%.4f accuracy=%.2f%% lr=%.3e",
                                self.global_step,
                                loss,
                                metrics["accuracy"] * 100,
                                self.optimizer.param_groups[0]["lr"],
                            )

                        if (
                            self.config.save_every > 0
                            and self.global_step > 0
                            and self.global_step % self.config.save_every == 0
                        ):
                            self._save_checkpoint()

                    if self.global_step >= max_steps:
                        break

                if self.global_step >= max_steps:
                    break
                epoch += 1

        self._save_checkpoint(suffix="final")

    def _training_step(self, batch: dict, accumulation_steps: int) -> tuple[float, dict, bool]:
        """Execute one DPO training step with the corrected objective."""
        if self.config.quantization is not None and self.config.quantization.enabled:
            set_quantization_step(unwrap_model(self.model), self.global_step)
        batch = self._move_to_device(batch)

        autocast_dtype = torch.bfloat16 if self.config.mixed_precision == "bf16" else torch.float16
        with autocast(device_type="cuda", dtype=autocast_dtype, enabled=self.use_amp):
            chosen_starts = batch.get("chosen_response_start")
            rejected_starts = batch.get("rejected_response_start")

            # FIX (review): policy CHOSEN branch WITH gradients.
            outputs = self.model(
                input_ids=batch["chosen_input_ids"],
                attention_mask=batch["chosen_attention_mask"],
            )
            chosen_logits = outputs["logits"] if isinstance(outputs, dict) else outputs
            chosen_policy_logprobs = _sequence_logprobs_from_logits(
                chosen_logits,
                batch["chosen_input_ids"],
                batch["chosen_attention_mask"],
                chosen_starts,
            )

            # FIX (review): policy REJECTED branch WITH gradients. The old code
            # computed this under no_grad from the current policy, so the loss
            # gradient only ever increased chosen log-probs. True DPO requires
            # gradients through BOTH branches (the objective pushes the chosen
            # margin up and the rejected margin down RELATIVE to π_ref).
            rejected_outputs = self.model(
                input_ids=batch["rejected_input_ids"],
                attention_mask=batch["rejected_attention_mask"],
            )
            rejected_logits = rejected_outputs["logits"] if isinstance(rejected_outputs, dict) else rejected_outputs
            rejected_policy_logprobs = _sequence_logprobs_from_logits(
                rejected_logits,
                batch["rejected_input_ids"],
                batch["rejected_attention_mask"],
                rejected_starts,
            )

            # FIX (review): frozen reference log-probs for BOTH branches under
            # no_grad — π_ref never receives gradients and stays in eval mode.
            with torch.no_grad():
                ref_chosen_outputs = self.reference_model(
                    input_ids=batch["chosen_input_ids"],
                    attention_mask=batch["chosen_attention_mask"],
                )
                ref_chosen_logits = (
                    ref_chosen_outputs["logits"]
                    if isinstance(ref_chosen_outputs, dict)
                    else ref_chosen_outputs
                )
                ref_chosen_logprobs = _sequence_logprobs_from_logits(
                    ref_chosen_logits,
                    batch["chosen_input_ids"],
                    batch["chosen_attention_mask"],
                    chosen_starts,
                ).detach()

                ref_rejected_outputs = self.reference_model(
                    input_ids=batch["rejected_input_ids"],
                    attention_mask=batch["rejected_attention_mask"],
                )
                ref_rejected_logits = (
                    ref_rejected_outputs["logits"]
                    if isinstance(ref_rejected_outputs, dict)
                    else ref_rejected_outputs
                )
                ref_rejected_logprobs = _sequence_logprobs_from_logits(
                    ref_rejected_logits,
                    batch["rejected_input_ids"],
                    batch["rejected_attention_mask"],
                    rejected_starts,
                ).detach()

            # FIX (review): true DPO loss (reference-anchored) + label smoothing
            # now actually wired through from DPOConfig.
            raw_loss = dpo_loss(
                chosen_policy_logprobs,
                rejected_policy_logprobs,
                beta=self.dpo_config.beta,
                chosen_ref_logprobs=ref_chosen_logprobs,
                rejected_ref_logprobs=ref_rejected_logprobs,
                label_smoothing=self.dpo_config.label_smoothing,
            )
            loss = raw_loss / accumulation_steps

        # Backward
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        with torch.no_grad():
            batch_count = float(chosen_policy_logprobs.numel())
            batch_correct = float(
                (chosen_policy_logprobs.detach() > rejected_policy_logprobs.detach())
                .float()
                .sum()
                .item()
            )
            self._metric_loss_sum += float(raw_loss.detach().float().cpu().item()) * batch_count
            self._metric_correct += batch_correct
            self._metric_count += batch_count

        self.micro_step += 1
        step_completed = self.micro_step % accumulation_steps == 0
        reported_loss = float(raw_loss.detach().float().cpu().item())
        reported_metrics = {
            "accuracy": batch_correct / batch_count if batch_count > 0 else 0.0,
        }

        if step_completed:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            if self.config.max_grad_norm > 0:
                clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1

            metric_totals = torch.tensor(
                [self._metric_loss_sum, self._metric_correct, self._metric_count],
                device=self.device,
                dtype=torch.float32,
            )
            if is_distributed():
                torch.distributed.all_reduce(metric_totals, op=torch.distributed.ReduceOp.SUM)
            total_loss, total_correct, total_count = metric_totals.tolist()
            if total_count > 0:
                reported_loss = total_loss / total_count
                reported_metrics = {"accuracy": total_correct / total_count}

            self._metric_loss_sum = 0.0
            self._metric_correct = 0.0
            self._metric_count = 0.0

        return reported_loss, reported_metrics, step_completed

    def _move_to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device) if isinstance(v, Tensor) else v for k, v in batch.items()}

    def _save_checkpoint(self, suffix: Optional[str] = None) -> None:
        # Rank 0 writes; all other ranks barrier so a subsequent load sees a
        # complete file.
        if not is_main_process():
            barrier()
            return

        tag = suffix or f"step{self.global_step}"
        path = self.config.output_dir / f"{self.config.run_name}_{tag}.pt"

        # Always save the unwrapped state_dict (no `module.` / `_orig_mod.` prefix).
        # NOTE: only the policy is saved — the reference model is a transient
        # frozen copy and must NOT be persisted into policy checkpoints.
        bare_model = unwrap_model(self.model)
        config_dict = None
        if hasattr(bare_model, "config"):
            config_dict = {k: v for k, v in bare_model.config.__dict__.items() if not k.startswith("_")}
        checkpoint_metadata = {
            "step": self.global_step,
            "run_name": self.config.run_name,
            "config": config_dict,
        }
        quantization_payload = get_quantization_payload(bare_model)
        if quantization_payload is not None:
            checkpoint_metadata["quantization"] = quantization_payload

        save_checkpoint(
            path,
            model_state=bare_model.state_dict(),
            optimizer_state=self.optimizer.state_dict(),
            **checkpoint_metadata,
        )
        self.logger.info(f"Saved checkpoint: {path}")
        barrier()


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[ModernDecoderLM, ModernLLMConfig]:
    """Load model from SFT checkpoint."""
    ckpt = load_checkpoint(checkpoint_path)

    if "config" not in ckpt or ckpt["config"] is None:
        raise ValueError(f"Checkpoint {checkpoint_path} missing config")

    config = ModernLLMConfig(**ckpt["config"])
    model = ModernDecoderLM(config)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    return model, config


def run_dpo(
    sft_checkpoint: Path,
    train_config: TrainingConfig,
    dpo_config: DPOConfig,
    preference_config: PreferenceDatasetConfig,
    tokenizer_name: str = "Xenova/text-embedding-ada-002",
    num_examples: Optional[int] = None,
) -> Path:
    """Run DPO training on an SFT model.

    Pre: sft_checkpoint exists with valid model state.
    Post: Returns path to final DPO checkpoint.
    """
    init_distributed()
    device = get_device()

    if is_main_process():
        print(f"Loading SFT model from {sft_checkpoint}")
    model, model_config = load_model_from_checkpoint(sft_checkpoint, device)

    # FIX (review): snapshot the frozen reference model BEFORE quantization is
    # applied to the policy. π_ref must remain the dense SFT policy that DPO's
    # KL anchor is defined against; if we copied after
    # prepare_model_for_quantization, the reference would inherit the low-bit
    # wrappers and the anchor would move with the quantization schedule.
    reference_model = copy.deepcopy(model)

    if train_config.quantization is not None and train_config.quantization.enabled:
        summary = prepare_model_for_quantization(model, train_config.quantization)
        if is_main_process():
            print(
                f"Quantization enabled: mode={summary.mode} "
                f"replaced_modules={len(summary.replaced_modules)}"
            )
    if is_main_process():
        print(f"Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
        print(
            "Reference model memory: a second frozen copy of the policy is kept "
            "on device (standard DPO requirement)"
        )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_main_process():
        print(f"Loading preference dataset: {preference_config.dataset_name}")
    with main_process_first():
        dataset = PreferenceDataset(
            preference_config,
            tokenizer,
            max_length=dpo_config.max_length,
            num_examples=num_examples,
        )
    if is_main_process():
        print(f"Preference pairs: {len(dataset)}")

    sampler = maybe_distributed_sampler(dataset, shuffle=True, seed=train_config.seed or 42)
    dataloader = DataLoader(
        dataset,
        batch_size=train_config.micro_batch_size,
        sampler=sampler,
        shuffle=False if sampler is not None else True,
        collate_fn=collate_preference_batch,
        num_workers=0,
        pin_memory=True,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
        betas=(0.9, 0.95),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=train_config.max_steps)

    trainer = DPOTrainer(
        model=model,
        optimizer=optimizer,
        train_dataloader=dataloader,
        config=train_config,
        dpo_config=dpo_config,
        lr_scheduler=scheduler,
        reference_model=reference_model,
    )

    if is_main_process():
        print(
            f"Starting DPO for {train_config.max_steps} steps "
            f"(beta={dpo_config.beta}, label_smoothing={dpo_config.label_smoothing})"
        )
    trainer.train()

    final_ckpt = train_config.output_dir / f"{train_config.run_name}_final.pt"
    if is_main_process():
        print(f"DPO complete. Final checkpoint: {final_ckpt}")
    return final_ckpt


def main() -> None:
    """CLI entrypoint for DPO training."""
    parser = argparse.ArgumentParser(description="Direct Preference Optimization")
    parser.add_argument(
        "--sft-checkpoint",
        type=Path,
        required=True,
        help="Path to SFT model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Pipeline config preset or JSON path",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Anthropic/hh-rlhf",
        help="Preference dataset name",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="DPO temperature parameter",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2000,
        help="Maximum training steps",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-6,
        help="Learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Effective batch size",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=1,
        help="Micro batch size",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs"),
        help="Output directory",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="dpo",
        help="Run name",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length",
    )

    args = parser.parse_args()

    if args.config:
        if Path(args.config).exists():
            pipeline_config = PipelineConfig.load(args.config)
            train_config = pipeline_config.get_dpo_config()
            preference_dataset = pipeline_config.dpo_dataset
            beta = pipeline_config.dpo_beta
        else:
            from modern_llm.config import get_pipeline_preset
            pipeline_config = get_pipeline_preset(args.config)
            train_config = pipeline_config.get_dpo_config()
            preference_dataset = pipeline_config.dpo_dataset
            beta = pipeline_config.dpo_beta
    else:
        train_config = TrainingConfig(
            run_name=args.run_name,
            dataset_name=args.dataset,
            tokenizer_name="Xenova/text-embedding-ada-002",
            output_dir=args.output_dir / args.run_name,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            gradient_accumulation_steps=scale_grad_accum_for_world_size(
                args.batch_size,
                args.micro_batch_size,
            ),
            learning_rate=args.lr,
            max_steps=args.max_steps,
            warmup_steps=50,
        )
        preference_dataset = args.dataset
        beta = args.beta

    dpo_config = DPOConfig(
        beta=beta,
        max_length=args.max_length,
    )

    preference_config = PreferenceDatasetConfig(
        dataset_name=preference_dataset,
        split="train",
    )

    run_dpo(
        sft_checkpoint=args.sft_checkpoint,
        train_config=train_config,
        dpo_config=dpo_config,
        preference_config=preference_config,
    )


if __name__ == "__main__":
    main()

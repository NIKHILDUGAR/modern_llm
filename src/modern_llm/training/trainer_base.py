"""Minimal training loop scaffold grounded in cross-entropy LM training (e.g., GPT family).

DDP-aware: when WORLD_SIZE > 1, the model is wrapped in DistributedDataParallel
and only rank 0 logs / saves checkpoints / runs the tqdm bar. When WORLD_SIZE
is unset or 1 the trainer behaves exactly as the previous single-GPU loop.
Checkpoints always store the unwrapped state_dict (no `module.` prefix), so
they remain interchangeable between single-GPU and multi-GPU runs.

REVIEW FIX (maths): `evaluate()` previously averaged *per-batch mean* losses,
which is only equal to the true token-mean cross-entropy when every batch
contains exactly the same number of scored target tokens. With padded batches
(e.g. SFT/eval data padded to `max_length`, where labels of pad positions are
-100) each batch mean weights its tokens differently and the resulting
"perplexity" is a biased estimate. The eval loop now accumulates
(sum of per-token CE, number of scored target tokens) so the reported loss and
perplexity are exact token-weighted averages, in both single-process and DDP
runs.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
from torch import nn, Tensor
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from modern_llm.config.train_config import TrainingConfig
from modern_llm.training.distributed import (
    get_device,
    init_distributed,
    is_distributed,
    is_main_process,
    reduce_mean,
    seed_everything,
    unwrap_model,
    world_size,
    wrap_ddp,
)
from modern_llm.quantization import get_quantization_payload, set_quantization_step
from modern_llm.utils.checkpointing import load_checkpoint, save_checkpoint
from modern_llm.utils.logging_utils import create_logger
from modern_llm.utils.trackers import NoOpTracker, Tracker, make_tracker


@dataclass
class Trainer:
    """Causal LM trainer with gradient accumulation, AMP, and DDP."""

    model: nn.Module
    optimizer: Optimizer
    train_dataloader: Iterable
    config: TrainingConfig
    eval_dataloader: Optional[Iterable] = None
    lr_scheduler: Optional[_LRScheduler] = None

    device: torch.device = field(init=False)
    logger: logging.Logger = field(init=False)
    metrics_path: Optional[Path] = field(init=False, default=None)
    use_amp: bool = field(init=False)
    scaler: Optional[GradScaler] = field(init=False, default=None)
    global_step: int = field(init=False, default=0)
    micro_step: int = field(init=False, default=0)
    # Epoch bookkeeping for resume (dataloader position within the epoch is
    # recovered by skipping micro-batches, see _micro_batches_to_skip).
    epoch: int = field(init=False, default=0)
    # Optional experiment tracker (wandb) — NoOpTracker when disabled.
    tracker: Tracker = field(init=False, default=None)

    def __post_init__(self) -> None:
        # 1. Bring up DDP (no-op when WORLD_SIZE<=1) and seed per rank.
        init_distributed()
        if self.config.seed is not None:
            seed_everything(self.config.seed)

        # 2. Place model on the per-rank device, then DDP + optional compile.
        # PyTorch recommends DDP-then-compile so inductor fuses through the
        # AllReduce hooks rather than graph-breaking at them.
        self.device = get_device()
        self.logger = create_logger(f"trainer.{self.config.run_name}")
        if is_main_process():
            self.metrics_path = self.config.output_dir / f"{self.config.run_name}_metrics.jsonl"
        self.model.to(self.device)
        # NOTE: wrap_ddp returns the bare model when WORLD_SIZE<=1.
        model_config = getattr(self.model, "config", None)
        matformer_sampling = bool(
            getattr(model_config, "use_matformer", False)
            and getattr(model_config, "matformer_train_sample", False)
        )
        self.model = wrap_ddp(
            self.model,
            static_graph=not matformer_sampling,
            find_unused_parameters=matformer_sampling,
        )
        if self.config.compile_model and hasattr(torch, "compile"):
            # python_reducer avoids the C++ DDP reducer's _broadcast_coalesced
            # call that dynamo cannot trace, which otherwise graph-breaks the
            # compiled region at every forward entry.
            from torch import _dynamo as torch_dynamo
            torch_dynamo.config.optimize_ddp = "python_reducer"
            self.model = torch.compile(self.model)  # type: ignore[attr-defined]

        # 3. AMP setup. bf16 needs no GradScaler; fp16 does.
        self.use_amp = self.config.mixed_precision in {"fp16", "bf16"} and self.device.type == "cuda"
        if self.config.mixed_precision == "fp16" and self.device.type == "cuda":
            self.scaler = GradScaler()
        else:
            self.scaler = None

        # Optional W&B tracking: one run on the main process; every other rank
        # logs nothing (NoOpTracker) so a DDP run produces a single timeline.
        if is_main_process() and self.config.use_wandb:
            self.tracker = make_tracker(
                use_wandb=True,
                wandb_project=self.config.wandb_project,
                run_name=self.config.run_name,
                config={
                    "run_name": self.config.run_name,
                    "dataset": self.config.dataset_name,
                    "batch_size": self.config.batch_size,
                    "micro_batch_size": self.config.micro_batch_size,
                    "learning_rate": self.config.learning_rate,
                    "max_steps": self.config.max_steps,
                    "mixed_precision": self.config.mixed_precision,
                },
            )
        else:
            self.tracker = NoOpTracker()

    # --------------------------------------------------------------- training

    def train(self) -> None:
        """Run the optimization loop.

        Pre:
            - model, optimizer, dataloaders initialized.
        Post:
            - checkpoints and logs emitted per configuration (rank 0 only).
        """
        # Resume: restore model/optimizer/scheduler/RNG state and continue from
        # the stored global_step. No-op when config.resume_from is None.
        if self.config.resume_from is not None:
            self._load_resume_state(self.config.resume_from)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accumulation_steps = self.config.gradient_accumulation_steps
        max_steps = self.config.max_steps

        epoch = self.epoch
        micro_batches_to_skip = self._micro_batches_to_skip()
        pbar = tqdm(
            total=max_steps,
            desc="Training",
            unit="step",
            dynamic_ncols=True,
            disable=not is_main_process(),
        )
        try:
            while self.global_step < max_steps:
                # Set the epoch on a DistributedSampler so each epoch gets a
                # different shuffling deterministic per rank.
                self._set_sampler_epoch(self.train_dataloader, epoch)

                for batch in self.train_dataloader:
                    if micro_batches_to_skip > 0:
                        # Fast-forward past the micro-batches already consumed
                        # in this epoch before the checkpoint was written.
                        micro_batches_to_skip -= 1
                        continue
                    prev_step = self.global_step
                    loss = self._training_step(batch, accumulation_steps)
                    step_completed = self.global_step > prev_step

                    if step_completed:
                        pbar.update(1)
                        train_perplexity = self._loss_to_perplexity(loss)

                        if is_main_process():
                            self._record_metrics(
                                {
                                    "phase": "train",
                                    "step": self.global_step,
                                    "loss": loss,
                                    "perplexity": train_perplexity,
                                    "lr": self.optimizer.param_groups[0]["lr"],
                                }
                            )

                        if (
                            self.config.log_every > 0
                            and self.global_step % self.config.log_every == 0
                            and is_main_process()
                        ):
                            self.logger.info(
                                "step=%d loss=%.4f ppl=%.2f lr=%.3e",
                                self.global_step,
                                loss,
                                train_perplexity,
                                self.optimizer.param_groups[0]["lr"],
                            )
                        if (
                            self.config.eval_every > 0
                            and self.eval_dataloader
                            and self.global_step > 0
                            and self.global_step % self.config.eval_every == 0
                        ):
                            metrics = self.evaluate()
                            if is_main_process():
                                self._record_metrics(
                                    {
                                        "phase": "eval",
                                        "step": self.global_step,
                                        "loss": metrics["loss"],
                                        "perplexity": metrics["perplexity"],
                                        "lr": self.optimizer.param_groups[0]["lr"],
                                    }
                                )
                                self.logger.info(
                                    "eval step=%d loss=%.4f ppl=%.2f",
                                    self.global_step,
                                    metrics["loss"],
                                    metrics["perplexity"],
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
                self.epoch = epoch
                micro_batches_to_skip = 0
        finally:
            pbar.close()
            self.tracker.finish()

        self._save_checkpoint(suffix="final")

    def _training_step(self, batch: Dict[str, Tensor], accumulation_steps: int) -> float:
        if self.config.quantization is not None and self.config.quantization.enabled:
            set_quantization_step(unwrap_model(self.model), self.global_step)
        batch = self._move_batch_to_device(batch)
        raw_loss = self._forward_loss(batch)
        micro_loss = raw_loss / accumulation_steps

        if self.use_amp and self.scaler is not None:
            self.scaler.scale(micro_loss).backward()
        else:
            micro_loss.backward()

        # Accumulate raw CE across micro-batches so the step-level log reports
        # mean(raw_loss), not the final micro-batch's (raw_loss / accum).
        self._accum_loss_sum = getattr(self, "_accum_loss_sum", 0.0) + float(raw_loss.detach().cpu())

        self.micro_step += 1
        step_completed = self.micro_step % accumulation_steps == 0
        reported_loss = float(raw_loss.detach().cpu())
        if step_completed:
            if self.use_amp and self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            if self.config.max_grad_norm > 0:
                clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            if self.use_amp and self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            reported_loss = self._accum_loss_sum / accumulation_steps
            self._accum_loss_sum = 0.0
            self.global_step += 1

        return reported_loss

    def _forward_loss(self, batch: Dict[str, Tensor]) -> Tensor:
        autocast_dtype = None
        if self.use_amp:
            autocast_dtype = torch.float16 if self.config.mixed_precision == "fp16" else torch.bfloat16
        with autocast(device_type="cuda", dtype=autocast_dtype, enabled=self.use_amp):
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                labels=batch.get("labels"),
            )
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if loss is None:
            raise ValueError("Model must return a loss when labels are provided.")
        return loss

    # ------------------------------------------------------------ evaluation

    @staticmethod
    def _count_scored_targets(batch: Dict[str, Tensor]) -> Optional[Tensor]:
        """Number of target tokens the model's CE loss actually averages over.

        FIX (review): needed so `evaluate()` can convert a per-batch mean loss
        into an exact token-weighted sum. `ModernDecoderLM.forward` computes a
        shifted cross-entropy over `labels[:, 1:]` with `ignore_index=-100`,
        so the scored-token count for a batch is the number of non-ignored
        entries in the *shifted* labels. When labels are absent we fall back to
        the shifted attention mask (packed pretraining windows use
        `labels == input_ids`, so both give the same count). Returns None only
        when neither field is available, in which case the caller falls back to
        the old per-batch-mean weighting.
        """
        labels = batch.get("labels")
        if isinstance(labels, Tensor):
            if labels.dim() == 2 and labels.size(1) > 1:
                # The model shifts: logits[:, :-1] predict labels[:, 1:].
                return (labels[:, 1:] != -100).sum().float()
            return (labels != -100).sum().float()
        attention_mask = batch.get("attention_mask")
        if isinstance(attention_mask, Tensor) and attention_mask.dim() == 2 and attention_mask.size(1) > 1:
            return attention_mask[:, 1:].sum().float()
        return None

    def evaluate(self) -> Dict[str, float]:
        if not self.eval_dataloader:
            return {"loss": float("nan"), "perplexity": float("nan")}
        self.model.eval()
        # fp32 accumulators: bf16 underflows/overflows in reduction easily.
        # FIX (review): `total_loss` now accumulates the per-batch loss weighted
        # by the number of scored target tokens and `total_weight` accumulates
        # those token counts, so avg_loss = sum(CE_i * n_i) / sum(n_i) is the
        # exact token-mean cross-entropy. The old code divided by the batch
        # count, which over-weights batches that contain many padding tokens.
        total_loss = torch.zeros(1, device=self.device, dtype=torch.float32)
        total_weight = torch.zeros(1, device=self.device, dtype=torch.float32)
        total_batches = torch.zeros(1, device=self.device, dtype=torch.float32)
        skipped = 0
        with torch.no_grad():
            for batch in self.eval_dataloader:
                batch = self._move_batch_to_device(batch)
                loss = self._forward_loss(batch).detach().float()
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                weight = self._count_scored_targets(batch)
                if weight is None or float(weight.item()) <= 0.0:
                    # Fallback: keep the previous per-batch-mean behaviour when
                    # the scored-token count cannot be determined.
                    weight = torch.ones(1, device=self.device, dtype=torch.float32)
                total_loss += loss * weight
                total_weight += weight
                total_batches += 1

        # Reduce so all ranks see identical eval numbers.
        if is_distributed():
            torch.distributed.all_reduce(total_loss, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(total_weight, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(total_batches, op=torch.distributed.ReduceOp.SUM)
            skipped_t = torch.tensor([skipped], device=self.device, dtype=torch.float32)
            torch.distributed.all_reduce(skipped_t, op=torch.distributed.ReduceOp.SUM)
            skipped = int(skipped_t.item())

        counted = float(total_batches.item())
        if counted == 0.0 or float(total_weight.item()) <= 0.0:
            if is_main_process():
                self.logger.warning("eval: every batch produced non-finite loss; skipped=%d", skipped)
            self.model.train()
            return {"loss": float("nan"), "perplexity": float("inf")}

        if skipped > 0 and is_main_process():
            self.logger.warning("eval: skipped %d non-finite batch losses", skipped)

        # FIX (review): token-weighted mean CE — see comment above.
        avg_loss = float((total_loss / total_weight).item())
        perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")
        self.model.train()
        return {"loss": avg_loss, "perplexity": perplexity}

    # ----------------------------------------------------------------- utils

    @staticmethod
    def _loss_to_perplexity(loss: float) -> float:
        return math.exp(loss) if math.isfinite(loss) and loss < 20 else float("inf")

    def _record_metrics(self, metrics: Dict[str, float | int | str]) -> None:
        if self.metrics_path is None:
            return
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, sort_keys=True) + "\n")
        # Structured record push to the optional tracker (NoOp unless wandb is
        # enabled); step-keyed so the wandb timeline aligns with global_step.
        # tracker can be None for test-only constructions that skip
        # __post_init__ (see test_trainer_metrics_logging).
        if self.tracker is not None:
            self.tracker.log(dict(metrics), step=int(metrics.get("step", self.global_step)))

    def _move_batch_to_device(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        return {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    @staticmethod
    def _set_sampler_epoch(loader, epoch: int) -> None:
        sampler = getattr(loader, "sampler", None)
        if isinstance(sampler, DistributedSampler):
            sampler.set_epoch(epoch)

    # ------------------------------------------------------------- resume

    def _trainer_state_payload(self) -> Dict[str, object]:
        """Everything needed to continue a run exactly: steps, epoch, RNG.

        RNG states (torch CPU + CUDA if present) matter because dropout,
        packing shuffles, and any sampled augmentation change the trajectory
        after a restart if the streams are not restored.
        """
        state: Dict[str, object] = {
            "global_step": self.global_step,
            "micro_step": self.micro_step,
            "epoch": self.epoch,
            "torch_rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        return state

    def _micro_batches_to_skip(self) -> int:
        """Micro-batches of the resumed epoch already consumed pre-checkpoint.

        global_step advances once per accumulation window, so the number of
        consumed micro-batches in the interrupted epoch is
        (steps_done_this_epoch * accumulation_steps). We conservatively
        approximate steps_done_this_epoch with global_step % steps_per_epoch
        when the loader length is known; 0 otherwise (epoch-boundary resume).
        """
        if self.global_step == 0:
            return 0
        loader_len = len(getattr(self.train_dataloader, "dataset", [])) or 0
        micro_per_step = self.config.gradient_accumulation_steps
        if loader_len:
            batches_per_epoch = math.ceil(loader_len / max(self.config.micro_batch_size, 1))
            steps_per_epoch = max(batches_per_epoch // max(micro_per_step, 1), 1)
            return (self.global_step % steps_per_epoch) * micro_per_step
        return 0

    def _load_resume_state(self, path: Path) -> None:
        """Restore model/optimizer/scheduler/trainer state from a checkpoint.

        Pre:  path exists, written by _save_checkpoint (has model_state,
              optimizer, trainer_state with global_step).
        Post: trainer continues from the checkpointed step; rank 0 logs the
              restored step. Dataloader position is approximated by
              _micro_batches_to_skip (documented approximation, not exact).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"resume_from checkpoint not found: {path}")
        payload = load_checkpoint(path)
        if "model_state" not in payload:
            raise ValueError(f"checkpoint {path} has no model_state; cannot resume")

        bare_model = unwrap_model(self.model)
        bare_model.load_state_dict(payload["model_state"])
        if payload.get("optimizer") is not None and self.optimizer is not None:
            self.optimizer.load_state_dict(payload["optimizer"])
        if self.lr_scheduler is not None and payload.get("lr_scheduler") is not None:
            self.lr_scheduler.load_state_dict(payload["lr_scheduler"])

        trainer_state = payload.get("trainer_state") or {}
        self.global_step = int(trainer_state.get("global_step", payload.get("step", 0) or 0))
        self.micro_step = int(trainer_state.get("micro_step", 0))
        self.epoch = int(trainer_state.get("epoch", 0))
        torch_rng = trainer_state.get("torch_rng_state")
        if isinstance(torch_rng, torch.Tensor):
            torch.set_rng_state(torch_rng.cpu().to(torch.uint8))
        cuda_rng = trainer_state.get("cuda_rng_state")
        if cuda_rng is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(cuda_rng)
            except Exception as exc:  # noqa: BLE001 - RNG restore is best-effort
                self.logger.warning("could not restore CUDA RNG state: %s", exc)

        if is_main_process():
            self.logger.info(
                "resumed from %s at global_step=%d (epoch=%d)",
                path, self.global_step, self.epoch,
            )

    def _save_checkpoint(self, suffix: Optional[str] = None) -> None:
        # Only rank 0 writes to disk; other ranks block until it finishes
        # so subsequent reads (e.g., resume) see a complete file.
        if not is_main_process():
            from modern_llm.training.distributed import barrier
            barrier()
            return

        tag = suffix or f"step{self.global_step}"
        path = self.config.output_dir / f"{self.config.run_name}_{tag}.pt"

        # Always strip DDP/torch.compile wrappers before reading state_dict.
        model_for_state = unwrap_model(self.model)

        config_dict = None
        config_obj = getattr(model_for_state, "config", None)
        if config_obj is not None and hasattr(config_obj, "__dict__"):
            config_dict = {k: v for k, v in config_obj.__dict__.items() if not k.startswith("_")}
        quantization_payload = get_quantization_payload(model_for_state)

        checkpoint_metadata = {
            "step": self.global_step,
            "run_name": self.config.run_name,
            "config": config_dict,
            # Full trainer state for exact resume (agent.md: every training
            # path must be resumable from its checkpoints).
            "trainer_state": self._trainer_state_payload(),
            # Scheduler state rides in metadata when a scheduler is attached,
            # so _load_resume_state can restore the LR trajectory exactly.
            "lr_scheduler": (
                self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None
            ),
        }
        if quantization_payload is not None:
            checkpoint_metadata["quantization"] = quantization_payload

        save_checkpoint(
            path,
            model_state=model_for_state.state_dict(),
            optimizer_state=self.optimizer.state_dict(),
            **checkpoint_metadata,
        )

        from modern_llm.training.distributed import barrier
        barrier()
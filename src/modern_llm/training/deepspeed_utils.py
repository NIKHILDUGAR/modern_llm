"""Optional DeepSpeed integration for the training stages (agent.md: any new
optional dependency must be import-gated and degrade gracefully).

Why DeepSpeed: the 2x4090 pretrain is optimizer-state bound (AdamW keeps 2
fp32 states per parameter). ZeRO stage 2 shards those across GPUs and enables
bigger batches / deeper models under the same param cap without activation
offload.

Usage (recommended path — a standalone launcher, keeps Trainer untouched):

    deepspeed scripts/train_deepspeed.py --deepspeed_config configs/deepspeed_z2.json ...

or, from Python:

    from modern_llm.training.deepspeed_utils import maybe_init_deepspeed
    engine, optimizer, _, _ = maybe_init_deepspeed(model, optimizer=optimizer)

Everything here degrades to a clear ImportError message when the `deepspeed`
package is absent; no training path depends on this module.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

logger = logging.getLogger(__name__)

DEFAULT_DEEPSPEED_CONFIG: Dict[str, Any] = {
    # ZeRO stage 2: optimizer states + gradients sharded across data-parallel
    # ranks; model parameters stay replicated (stage 3 is opt-in via config).
    "zero_optimization": {
        "stage": 2,
        "overlap_comm": True,
        "contiguous_gradients": True,
    },
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",
    # bf16 preferred at this scale; fp16 needs loss scaling which the
    # GradScaler-free Trainer path does not drive.
    "bf16": {"enabled": True},
    "wall_clock_breakdown": False,
}


def _require_deepspeed():
    try:
        import deepspeed  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "DeepSpeed integration requested but the 'deepspeed' package is not "
            "installed. Install with: pip install deepspeed (and match your CUDA "
            "toolkit, e.g. DS_BUILD_OPS=0 for the python-only build)."
        ) from exc
    return deepspeed


def zero_stage_from_config(ds_config: Optional[Dict[str, Any]]) -> int:
    """Extract the ZeRO stage from a DeepSpeed config dict (default 2)."""
    if not ds_config:
        return DEFAULT_DEEPSPEED_CONFIG["zero_optimization"]["stage"]
    zero = ds_config.get("zero_optimization", {})
    stage = zero.get("stage", 0)
    try:
        return int(stage)
    except (TypeError, ValueError):
        return 0


def maybe_init_deepspeed(
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    model_parameters=None,
    args_dict: Optional[Dict[str, Any]] = None,
    ds_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Optimizer, Any, Any]:
    """Wrap (model, optimizer) into a DeepSpeed engine.

    Pre:  torch.distributed initialised (torchrun/deepspeed launcher).
    Post: (engine, optimizer, dataloader(None), lr_scheduler(None)) — the
          engine owns stepping; callers must use engine.backward()/step()
          instead of raw loss.backward()/optimizer.step().
    """
    deepspeed = _require_deepspeed()
    if ds_config is None:
        ds_config = dict(DEFAULT_DEEPSPEED_CONFIG)
    if args_dict is None:
        args_dict = {}
    engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        model_parameters=model_parameters,
        args=args_dict,
        config=ds_config,
    )
    stage = zero_stage_from_config(ds_config)
    logger.info("DeepSpeed engine initialised (ZeRO stage %d)", stage)
    return engine, optimizer, None, None


def load_ds_config(path: Optional[str]) -> Dict[str, Any]:
    """Load a DeepSpeed JSON config, falling back to the ZeRO-2 default."""
    if path is None:
        return dict(DEFAULT_DEEPSPEED_CONFIG)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_deepspeed_checkpoint(engine: Any, path: Path, tag: str = "final") -> None:
    """Persist a DeepSpeed engine checkpoint (rank 0 only, engine handles sharding).

    DeepSpeed checkpoints are engine-specific directories (not the repo's
    .pt format) — resume via `engine.load_checkpoint` / the deepspeed launcher,
    never via utils/checkpointing.load_checkpoint.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    engine.save_checkpoint(str(path), tag=tag)

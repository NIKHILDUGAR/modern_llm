#!/usr/bin/env python3
"""Standalone DeepSpeed launcher for the modern_llm pretraining stage.

Kept separate from scripts/run_pipeline.py so the deepspeed dependency stays
optional: the standard pipeline does not change, and ZeRO-2/3 runs are an
opt-in path with identical model/config semantics (agent.md: minimal edits,
import-gated optional dependencies).

Usage (from the repo root):
    deepspeed scripts/train_deepspeed.py \
        --config configs/lm_75m_2x4090.json \
        --deepspeed-config configs/deepspeed_z2.json \
        --resume experiments/runs/lm/lm_step20000.pt      # optional resume

ZeRO stage is read from the JSON config's zero_optimization.stage
(2 = optimizer+gradient sharding, recommended on 2x4090; 3 = full sharding).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSpeed pretraining launcher")
    parser.add_argument("--config", type=Path, required=True,
                        help="Pipeline/model JSON config (same file the standard pipeline uses)")
    parser.add_argument("--deepspeed-config", type=Path, default=None,
                        help="DeepSpeed JSON config; default = built-in ZeRO-2 recipe")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Optional .pt checkpoint written by the standard Trainer")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Injected by the deepspeed launcher (do not set manually)")
    args, _ = parser.parse_known_args()
    # DeepSpeed injects --local_rank; relay it into the distributed env.
    import os

    if args.local_rank >= 0 and "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)

    import json

    import torch

    from modern_llm.config.model_config import ModernLLMConfig
    from modern_llm.models.transformer import ModernDecoderLM
    from modern_llm.training.deepspeed_utils import (
        load_ds_config,
        maybe_init_deepspeed,
    )
    from modern_llm.training.distributed import get_device, init_distributed, is_main_process
    from modern_llm.utils.checkpointing import load_checkpoint

    init_distributed()
    device = get_device()

    cfg_payload = json.loads(args.config.read_text())
    model_cfg_payload = cfg_payload.get("model", cfg_payload)
    config = ModernLLMConfig(**model_cfg_payload)
    model = ModernDecoderLM(config)
    model.to(device)

    if args.resume:
        payload = load_checkpoint(args.resume)
        model.load_state_dict(payload["model_state"])
        if is_main_process():
            print(f"[deepspeed] loaded weights from {args.resume}")

    engine, optimizer, _, _ = maybe_init_deepspeed(
        model,
        model_parameters=model.parameters(),
        ds_config=load_ds_config(str(args.deepspeed_config) if args.deepspeed_config else None),
        args_dict={"local_rank": args.local_rank},
    )

    if is_main_process():
        total = sum(p.numel() for p in engine.module.parameters()) / 1e6
        print(f"[deepspeed] model: {total:.1f}M params on {device}")

    # Data: the same packed-shard pretrain dataset the standard pipeline uses
    # (data/tokenized/pretrain_mix/ per plan.md section 4).
    from modern_llm.data.lm_datasets import load_packed_pretrain_dataset

    data_dir = cfg_payload.get("pretrain_data_dir", "data/tokenized/pretrain_mix")
    seq_len = int(cfg_payload.get("seq_len", config.max_seq_len))
    dataset = load_packed_pretrain_dataset(data_dir, seq_len=seq_len)
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=cfg_payload.get("micro_batch_size", 4),
        shuffle=True,
        num_workers=0,
    )

    engine.train()
    step = 0
    max_steps = int(cfg_payload.get("max_steps", 1000))
    for batch in loader:
        if step >= max_steps:
            break
        batch = {k: v.to(engine.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        out = engine(input_ids=batch["input_ids"], labels=batch.get("labels"))
        loss = out["loss"] if isinstance(out, dict) else out
        engine.backward(loss)
        engine.step()
        if is_main_process() and step % 50 == 0:
            print(f"[deepspeed] step={step} loss={float(loss.detach()):.4f}")
        step += 1

    if is_main_process():
        print(f"[deepspeed] done after {step} steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())

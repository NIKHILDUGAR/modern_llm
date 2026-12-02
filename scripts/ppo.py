#!/usr/bin/env python3
"""PPO (RLAIF/RLVR) training script for Modern LLM.

Usage:
    python scripts/ppo.py --sft-checkpoint PATH --dataset PATH [--config CONFIG]
    python scripts/ppo.py --sft-checkpoint experiments/runs/sft/final.pt \
        --dataset data/prompts_math.jsonl --num-generations 4

This script runs the PPO alignment stage (Schulman et al., 2017) with a
verifiable-reward default (RLVR) on YOUR SFT model.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from modern_llm.training.train_ppo import main

if __name__ == "__main__":
    main()

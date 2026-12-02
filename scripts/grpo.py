#!/usr/bin/env python3
"""GRPO / CISPO (RLVR) training script for Modern LLM.

Usage:
    python scripts/grpo.py --sft-checkpoint PATH --dataset PATH [--algorithm grpo|cispo]
    python scripts/grpo.py --sft-checkpoint experiments/runs/sft/final.pt \
        --dataset data/prompts_math.jsonl --algorithm cispo --num-generations 8

Group Relative Policy Optimization (Shao et al., 2024) with the CISPO
(MiniMax-M1) clipped-importance-weight update as an alternative objective.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from modern_llm.training.train_grpo import main

if __name__ == "__main__":
    main()

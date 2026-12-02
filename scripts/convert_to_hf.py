#!/usr/bin/env python3
"""Convert a modern_llm .pt checkpoint into a HuggingFace model directory.

Usage:
    python scripts/convert_to_hf.py --checkpoint PATH [--output-dir PATH] [--tokenizer PATH]
    python scripts/convert_to_hf.py \
        --checkpoint experiments/runs/sft/sft_final.pt \
        --output-dir hf_exports/modern_llm_sft

Output: config.json + model.safetensors + tokenizer + generation_config.json,
loadable via transformers AutoModelForCausalLM after registering the
modern_llm classes (see src/modern_llm/hf/export.py::register_with_autoclasses).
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
    parser = argparse.ArgumentParser(description="modern_llm -> HuggingFace export")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to a .pt checkpoint (Trainer/DPO/PPO output)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="HF output directory (default: <checkpoint_dir>/hf_export)")
    parser.add_argument("--tokenizer", type=str, default=None,
                        help="Tokenizer path/name (default: repo 16k BPE, else legacy cl100k)")
    args = parser.parse_args()

    try:
        from modern_llm.hf.export import export_checkpoint_to_hf
    except ImportError as exc:
        print(f"[convert] transformers is required for HF export: {exc}", file=sys.stderr)
        return 1

    out_dir = args.output_dir or (args.checkpoint.parent / "hf_export")
    print(f"[convert] checkpoint: {args.checkpoint}")
    print(f"[convert] output:     {out_dir}")
    path = export_checkpoint_to_hf(args.checkpoint, out_dir, tokenizer_path=args.tokenizer)
    print(f"[convert] done. Load with:")
    print(f"    from modern_llm.hf.export import register_with_autoclasses; register_with_autoclasses()")
    print(f"    model = AutoModelForCausalLM.from_pretrained('{path}')")
    return 0


if __name__ == "__main__":
    sys.exit(main())

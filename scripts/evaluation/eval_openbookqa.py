#!/usr/bin/env python3
"""OpenBookQA (Mihaylov et al., 2018) multiple-choice evaluation.

Protocol:
    Zero-shot completion scoring in the AI2 style: the question stem and the
    four choices are rendered quiz-style, and the model picks the answer whose
    " {letter}" continuation gets the highest next-token log-prob (shared
    `mc_argmax` from `_eval_common`). Accuracy reported overall; the `main`
    config has no dev few-shot examples, so we run 0-shot like the original
    harness's openbookqa task.

Usage:
    python scripts/evaluation/eval_openbookqa.py \
        --checkpoint experiments/runs/gpu-full/gpu-full-sft/gpu-full-sft_final.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from _eval_common import DEFAULT_TOKENIZER, load_scratch_model, mc_argmax

DEFAULT_CKPT = "experiments/runs/gpu-full/gpu-full-sft/gpu-full-sft_final.pt"
LETTERS = ["A", "B", "C", "D", "E"]


def format_question(question: str, choice_texts) -> str:
    prompt = question.strip()
    for letter, choice in zip(LETTERS, choice_texts):
        prompt += f"\n{letter}. {choice}"
    prompt += "\nAnswer:"
    return prompt


def evaluate_openbookqa(model, tokenizer, device: str, split: str, max_samples: int) -> dict:
    ds = load_dataset("allenai/openbookqa", "main", split=split)
    if max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))

    total_correct = 0
    total_count = 0
    for ex in tqdm(ds, desc="Evaluating OpenBookQA"):
        prompt = format_question(ex["question_stem"], ex["choices"]["text"])
        gold = LETTERS.index(ex["answerKey"])
        choices = [f" {letter}" for letter in LETTERS[: len(ex["choices"]["text"])]]
        pred = mc_argmax(model, tokenizer, prompt, choices, device, length_normalize=False)
        is_correct = int(pred == gold)
        total_correct += is_correct
        total_count += 1

    return {
        "accuracy": total_correct / total_count if total_count else 0.0,
        "correct": total_correct,
        "total": total_count,
        "split": split,
        "n_shot": 0,
    }


def main():
    parser = argparse.ArgumentParser(description="OpenBookQA evaluation")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--split", type=str, default="test",
                        help="test (500, labeled) or validation (500, labeled)")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="0 = run the full split; otherwise cap")
    parser.add_argument("--output", type=str,
                        default="experiments/results/openbookqa_metrics.json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Loading model: {args.checkpoint}")
    model, tokenizer = load_scratch_model(args.checkpoint, args.device, args.tokenizer)

    print(f"Evaluating OpenBookQA ({args.split}, 0-shot)...")
    results = evaluate_openbookqa(model, tokenizer, args.device, args.split, args.max_samples)
    results["model"] = str(args.checkpoint)

    print(f"\nOpenBookQA Accuracy: {results['accuracy']:.2%} ({results['correct']}/{results['total']})")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

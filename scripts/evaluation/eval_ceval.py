#!/usr/bin/env python3
"""C-Eval (Huang et al., 2023) 5-shot multiple-choice evaluation (Chinese).

Protocol (matches the C-Eval paper):
    For each of the 52 subject configs, build a 5-shot prompt from the `dev`
    split (5 examples/subject) with the paper's Chinese template, append the
    question, and score the completions " A"/" B"/" C"/" D" by next-token
    log-prob (shared `mc_argmax`). Labels are public on the `val` split (1 346
    questions); the `test` split labels are withheld, so val is the default —
    the reported "C-Eval val" number is directly comparable across checkpoints.

Usage:
    python scripts/evaluation/eval_ceval.py \
        --checkpoint experiments/runs/gpu-full/gpu-full-sft/gpu-full-sft_final.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from datasets import get_dataset_config_names, load_dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from _eval_common import DEFAULT_TOKENIZER, load_scratch_model, mc_argmax

DEFAULT_CKPT = "experiments/runs/gpu-full/gpu-full-sft/gpu-full-sft_final.pt"
LETTERS = ["A", "B", "C", "D"]

# The Chinese multiple-choice template from the C-Eval paper (Appendix B);
# consistent few-shot formatting matters because Chinese tokenizers vary.
HEADER_TEMPLATE = "以下是中国关于{subject}的单项选择题，请选出其中的正确答案。\n\n"


def format_example(ex: dict, include_answer: bool) -> str:
    prompt = str(ex["question"]).strip()
    for letter, choice in zip(LETTERS, ex["choices"]):
        prompt += f"\n{letter}. {str(choice).strip()}"
    prompt += "\n答案："
    if include_answer:
        prompt += f" {LETTERS[ex['answer']]}\n\n"
    return prompt


def build_prompt(dev_examples, question_ex, subject: str, n_shot: int) -> str:
    header = HEADER_TEMPLATE.format(subject=subject)
    shots = "".join(
        format_example(dev_examples[i], include_answer=True)
        for i in range(min(n_shot, len(dev_examples)))
    )
    return header + shots + format_example(question_ex, include_answer=False)


def evaluate_ceval(model, tokenizer, device: str, n_shot: int,
                   max_samples_per_subject: int, split: str) -> dict:
    try:
        subjects = get_dataset_config_names("ceval/ceval-exam")
    except Exception as exc:  # noqa: BLE001 - surface a clear, actionable error
        raise RuntimeError(
            "Could not list C-Eval subject configs; check network/HF cache. "
            f"Underlying error: {exc}"
        ) from exc
    subjects = [s for s in subjects if s not in {"all"}]

    by_subject = defaultdict(lambda: {"correct": 0, "total": 0})
    total_correct = 0
    total_count = 0

    for subject in tqdm(subjects, desc="Evaluating C-Eval subjects"):
        try:
            dev = load_dataset("ceval/ceval-exam", subject, split="dev")
            test = load_dataset("ceval/ceval-exam", subject, split=split)
        except Exception as exc:  # noqa: BLE001
            print(f"[ceval] WARN: subject {subject!r} failed to load ({exc}); skipping.")
            continue
        if split == "test":
            # The test split ships answer == -1 (labels withheld); only val has
            # gold labels. Fail loudly instead of reporting garbage accuracy.
            labeled = [ex for ex in test if 0 <= int(ex["answer"]) < len(LETTERS)]
            if not labeled:
                print(f"[ceval] subject {subject!r}: test split is unlabeled; "
                      "use --split val for the official public metric.")
                continue
            test = labeled
        if max_samples_per_subject > 0:
            test = test.select(range(min(max_samples_per_subject, len(test))))

        for ex in test:
            prompt = build_prompt(dev, ex, subject, n_shot)
            choices = [f" {letter}" for letter in LETTERS]
            pred = mc_argmax(model, tokenizer, prompt, choices, device, length_normalize=False)
            is_correct = int(pred == int(ex["answer"]))
            by_subject[subject]["correct"] += is_correct
            by_subject[subject]["total"] += 1
            total_correct += is_correct
            total_count += 1

    per_subject = {
        s: {"accuracy": v["correct"] / v["total"] if v["total"] else 0.0, **v}
        for s, v in by_subject.items()
    }
    return {
        "accuracy": total_correct / total_count if total_count else 0.0,
        "correct": total_correct,
        "total": total_count,
        "per_subject": per_subject,
        "n_shot": n_shot,
        "split": split,
    }


def main():
    parser = argparse.ArgumentParser(description="C-Eval 5-shot evaluation")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--n-shot", type=int, default=5)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"],
                        help="val has public labels; test labels are withheld")
    parser.add_argument("--max-samples-per-subject", type=int, default=0,
                        help="0 = run full split; otherwise cap per subject")
    parser.add_argument("--output", type=str,
                        default="experiments/results/ceval_metrics.json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Loading model: {args.checkpoint}")
    model, tokenizer = load_scratch_model(args.checkpoint, args.device, args.tokenizer)

    print(f"Evaluating C-Eval ({args.n_shot}-shot, split={args.split})...")
    results = evaluate_ceval(model, tokenizer, args.device, args.n_shot,
                             args.max_samples_per_subject, args.split)
    results["model"] = str(args.checkpoint)

    print(f"\nC-Eval ({args.split}) Accuracy: {results['accuracy']:.2%} "
          f"({results['correct']}/{results['total']})")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

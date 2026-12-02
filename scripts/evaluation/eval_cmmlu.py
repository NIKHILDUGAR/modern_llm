#!/usr/bin/env python3
"""C-MMLU (Li et al., 2023) 5-shot multiple-choice evaluation (Chinese MMLU).

Protocol (mirrors the CMMLU paper):
    For each of the 67 subject configs, build a 5-shot prompt from the `dev`
    split with the paper's Chinese template, append the question, and score
    the completions " A"/" B"/" C"/" D" by next-token log-prob (shared
    `mc_argmax`). Accuracy is reported overall and per-subject.

Usage:
    python scripts/evaluation/eval_cmmlu.py \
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

# Chinese multiple-choice template used by the CMMLU evaluation code
# (https://github.com/haonan-li/CMMLU).
HEADER_TEMPLATE = "以下是关于{subject}的单项选择题，请直接给出正确答案的选项。\n\n"

# English config name -> Chinese subject name (from the CMMLU repo mapping) so
# the few-shot header reads naturally for Chinese-tuned checkpoints.
SUBJECT_ZH = {
    "agronomy": "农学", "anatomy": "解剖学", "ancient_chinese": "古汉语",
    "arts": "艺术学", "astronomy": "天文学", "business_ethics": "商业伦理",
    "chinese_civil_service_exam": "中国公务员考试", "chinese_driving_rule": "中国驾驶规则",
    "chinese_food_culture": "中国饮食文化", "chinese_foreign_policy": "中国外交政策",
    "chinese_history": "中国历史", "chinese_literature": "中国文学",
    "chinese_teacher_qualification": "中国教师资格", "clinical_knowledge": "临床知识",
    "college_actuarial_science": "大学精算学", "college_education": "大学教育学",
    "college_engineering_hydrology": "大学工程水文学", "college_law": "大学法学",
    "college_logic": "大学逻辑学", "college_medicine": "大学医学",
    "college_computer_science": "大学计算机", "college_concepts": "大学概念",
    "college_mathematics": "大学数学", "college_physics": "大学物理",
    "college_chemistry": "大学化学", "computer_network": "计算机网络",
    "computer_science": "计算机科学", "computer_security": "计算机安全",
    "conceptual_physics": "概念物理", "construction_project_management": "建设工程管理",
    "cost_accounting": "成本会计", "college_biology": "大学生物",
    "data_structure_and_algorithms": "数据结构与算法", "electricity": "电学",
    "elementary_information_and_technology": "初等信息技术", "elementary_mathematics": "初等数学",
    "ethnology": "民族学", "food_science": "食品科学", "genetics": "遗传学",
    "global_facts": "全球事实", "high_school_biology": "高中生物",
    "high_school_chemistry": "高中化学", "high_school_geography": "高中地理",
    "high_school_mathematics": "高中数学", "high_school_physics": "高中物理",
    "high_school_politics": "高中政治", "high_school_chinese": "高中语文",
    "human_aging": "人类衰老", "ideology_and_chinese_characteristics": "思想与中国特色社会主义理论",
    "international_law": "国际法", "jurisprudence": "法理学", "legal_and_moral_foundations": "法律与道德基础",
    "logical_fallacies": "逻辑谬误", "machine_learning": "机器学习", "management": "管理学",
    "marketing": "市场营销", "marxist_theory": "马克思主义理论", "modern_chinese": "现代汉语",
    "nutrition": "营养学", "philosophy": "哲学", "prehistory": "史前史",
    "professional_accounting": "职业会计", "professional_law": "职业法律",
    "professional_medicine": "职业医学", "professional_psychology": "职业心理学",
    "public_relations": "公共关系", "security_study": "安全研究", "sociology": "社会学",
    "sports_science": "体育学", "traditional_chinese_medicine": "中医学",
    "virology": "病毒学", "world_history": "世界历史", "world_religions": "世界宗教",
}


def format_example(ex: dict, include_answer: bool) -> str:
    prompt = str(ex["Question"]).strip()
    # CMMLU rows carry the four choices under scalar keys A/B/C/D and the
    # gold letter under "Answer" (e.g. "A").
    for letter in LETTERS:
        prompt += f"\n{letter}. {str(ex[letter]).strip()}"
    prompt += "\n答案："
    if include_answer:
        prompt += f" {str(ex['Answer']).strip().upper()}\n\n"
    return prompt


def build_prompt(dev_examples, question_ex, subject: str, n_shot: int) -> str:
    header = HEADER_TEMPLATE.format(subject=SUBJECT_ZH.get(subject, subject))
    shots = "".join(
        format_example(dev_examples[i], include_answer=True)
        for i in range(min(n_shot, len(dev_examples)))
    )
    return header + shots + format_example(question_ex, include_answer=False)


def evaluate_cmmlu(model, tokenizer, device: str, n_shot: int,
                   max_samples_per_subject: int) -> dict:
    try:
        subjects = get_dataset_config_names("haonan-li/cmmlu")
    except Exception as exc:  # noqa: BLE001 - surface a clear, actionable error
        raise RuntimeError(
            "Could not list CMMLU subject configs; check network/HF cache. "
            f"Underlying error: {exc}"
        ) from exc

    by_subject = defaultdict(lambda: {"correct": 0, "total": 0})
    total_correct = 0
    total_count = 0

    for subject in tqdm(subjects, desc="Evaluating CMMLU subjects"):
        try:
            dev = load_dataset("haonan-li/cmmlu", subject, split="dev")
            test = load_dataset("haonan-li/cmmlu", subject, split="test")
        except Exception as exc:  # noqa: BLE001
            print(f"[cmmlu] WARN: subject {subject!r} failed to load ({exc}); skipping.")
            continue
        if max_samples_per_subject > 0:
            test = test.select(range(min(max_samples_per_subject, len(test))))

        for ex in test:
            prompt = build_prompt(dev, ex, subject, n_shot)
            gold = LETTERS.index(str(ex["Answer"]).strip().upper())
            choices = [f" {letter}" for letter in LETTERS]
            pred = mc_argmax(model, tokenizer, prompt, choices, device, length_normalize=False)
            is_correct = int(pred == gold)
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
    }


def main():
    parser = argparse.ArgumentParser(description="CMMLU 5-shot evaluation")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--n-shot", type=int, default=5)
    parser.add_argument("--max-samples-per-subject", type=int, default=0,
                        help="0 = run full test set; otherwise cap per subject")
    parser.add_argument("--output", type=str,
                        default="experiments/results/cmmlu_metrics.json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Loading model: {args.checkpoint}")
    model, tokenizer = load_scratch_model(args.checkpoint, args.device, args.tokenizer)

    print(f"Evaluating CMMLU ({args.n_shot}-shot)...")
    results = evaluate_cmmlu(model, tokenizer, args.device, args.n_shot,
                             args.max_samples_per_subject)
    results["model"] = str(args.checkpoint)

    print(f"\nCMMLU Accuracy: {results['accuracy']:.2%} ({results['correct']}/{results['total']})")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

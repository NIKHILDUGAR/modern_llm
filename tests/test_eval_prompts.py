"""Network-free tests for the MC benchmark eval prompt formatting.

The benchmark runners (eval_ceval / eval_cmmlu / eval_openbookqa) talk to the
HF hub; the prompt-construction helpers are pure functions and are what
actually determine comparability across checkpoints (agent.md: never compare
eval numbers across prompt formats). These tests pin the formats so a silent
template change fails CI. torch/transformers are import-gated because the
eval modules import `_eval_common`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="eval modules import torch via _eval_common")
pytest.importorskip("transformers", reason="eval modules import transformers via _eval_common")

EVAL_DIR = Path(__file__).resolve().parents[1] / "scripts" / "evaluation"
for p in (str(EVAL_DIR.parents[1]), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_ceval import build_prompt as ceval_prompt, format_example as ceval_format  # noqa: E402
from eval_cmmlu import build_prompt as cmmlu_prompt, format_example as cmmlu_format  # noqa: E402
from eval_openbookqa import format_question as obqa_format  # noqa: E402


def test_openbookqa_question_format():
    text = obqa_format(
        "The sun is responsible for",
        ["puppies learning new tricks", "children growing up and getting old",
         "flowers wilting in a vase", "plants sprouting, blooming and wilting"],
    )
    assert text.startswith("The sun is responsible for")
    for letter in ("A", "B", "C", "D"):
        assert f"\n{letter}. " in text
    assert text.endswith("\nAnswer:")
    # No answer ever leaks into the scored prompt.
    assert "Answer: A" not in text


def test_ceval_five_shot_format():
    dev = [
        {"question": "下列哪项是光源？", "choices": ["月亮", "太阳", "镜子", "白纸"], "answer": 1},
    ]
    question = {"question": "水的化学式是什么？", "choices": ["H2O", "CO2", "O2", "N2"], "answer": 0}
    prompt = ceval_prompt(dev, question, "化学", n_shot=1)
    # Paper template header with the Chinese subject name.
    assert prompt.startswith("以下是中国关于化学的单项选择题")
    assert "答案： B" in prompt  # few-shot examples show their gold letter
    assert prompt.rstrip().endswith("答案：")  # scored question ends open
    assert "答案： B\n\n" in prompt  # dev example's answer block terminates with two newlines


def test_ceval_format_marks_gold():
    ex = {"question": "1+1=?", "choices": ["1", "2", "3", "4"], "answer": 1}
    with_answer = ceval_format(ex, include_answer=True)
    assert with_answer.endswith("答案： B\n\n")
    without = ceval_format(ex, include_answer=False)
    assert without.endswith("答案：")
    assert "2" in without and "答案： B" not in without


def test_cmmlu_five_shot_format_scalar_choice_keys():
    dev = [{"Question": "地球绕什么转？", "A": "太阳", "B": "月亮", "C": "火星", "D": "金星", "Answer": "A"}]
    question = {"Question": "一年有几个月？", "A": "10", "B": "11", "C": "12", "D": "13", "Answer": "C"}
    prompt = cmmlu_prompt(dev, question, "elementary_mathematics", n_shot=1)
    # Chinese subject name resolved from the config-id map.
    assert prompt.startswith("以下是关于初等数学的单项选择题")
    assert "\nA. 太阳" in prompt
    assert "答案： A" in prompt  # few-shot answer visible
    assert prompt.rstrip().endswith("答案：")


def test_cmmlu_format_lowercase_answer_normalized():
    ex = {"Question": "Q?", "A": "a", "B": "b", "C": "c", "D": "d", "Answer": "b"}
    with_answer = cmmlu_format(ex, include_answer=True)
    assert with_answer.endswith("答案： B\n\n")

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class RewardResult:
    reward: float
    format_reward: float
    answer_reward: float


def has_required_format(response: str) -> bool:
    return bool(re.search(r"<think>.*?</think>", response, flags=re.DOTALL)) and bool(
        re.search(r"<answer>.*?</answer>", response, flags=re.DOTALL)
    )


def parse_number(text: str) -> float:
    return float(Fraction(text.strip().replace(",", "")))


def extract_final_answer(response: str) -> str | None:
    match = re.search(r"<answer>(.*?)</answer>", response, flags=re.DOTALL)
    if not match:
        return None
    numbers = re.findall(r"-?\d+\.\d+|-?\d+/\d+|-?\d+", match.group(1).replace(",", ""))
    return numbers[-1] if numbers else None


def math_reward(response: str, answer: str, format_correct_reward: float = 1.25) -> RewardResult:
    format_reward = format_correct_reward if has_required_format(response) else -1.0
    pred = extract_final_answer(response)
    if pred is None:
        answer_reward = -1.0
    else:
        try:
            answer_reward = 1.0 if abs(parse_number(pred) - parse_number(answer)) < 1e-5 else -1.0
        except (ValueError, ZeroDivisionError):
            answer_reward = -1.0
    return RewardResult(format_reward + answer_reward, format_reward, answer_reward)

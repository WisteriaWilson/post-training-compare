from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import yaml
from transformers import AutoTokenizer

from src.data.math_datasets import MathExample, load_math_dataset
from src.inference.base import GenerationConfig, GenerationEngine
from src.inference.hf_engine import HFGenerationEngine
from src.inference.vllm_engine import VLLMGenerationEngine
from src.inference.vllm_server_engine import VLLMServerEngine
from src.rewards.math_rewards import math_reward


@dataclass(frozen=True)
class EvalMetrics:
    accuracy: float
    format_accuracy: float
    avg_reward: float
    avg_response_len: float
    tokens_per_second: float
    total_examples: int


class MathEvaluator:
    def __init__(self, engine: GenerationEngine, generation_config: GenerationConfig):
        self.engine = engine
        self.generation_config = generation_config

    def evaluate(self, examples: list[MathExample]) -> EvalMetrics:
        started = time.perf_counter()
        generations = self.engine.generate(
            [example.prompt for example in examples],
            self.generation_config,
        )
        elapsed = max(time.perf_counter() - started, 1e-9)
        correct = format_correct = token_sum = char_len_sum = 0
        reward_sum = 0.0
        for example, generation in zip(examples, generations, strict=False):
            reward = math_reward(generation.text, example.answer)
            correct += int(reward.answer_reward > 0)
            format_correct += int(reward.format_reward > 0)
            reward_sum += reward.reward
            token_sum += generation.token_count or 0
            char_len_sum += len(generation.text)
        total = max(len(examples), 1)
        return EvalMetrics(
            correct / total,
            format_correct / total,
            reward_sum / total,
            char_len_sum / total,
            token_sum / elapsed if token_sum else 0.0,
            len(examples),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--engine", choices=["hf", "vllm", "vllm-server"], default="hf")
    args = parser.parse_args()
    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    generation = GenerationConfig(**config["generation"])
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["name_or_path"])
    examples = load_math_dataset(
        config["dataset"]["name"],
        split=config["dataset"].get("split", "test"),
        limit=config["dataset"].get("limit"),
        tokenizer=tokenizer,
        path=config["dataset"].get("path"),
        subset=config["dataset"].get("subset"),
    )
    if args.engine == "hf":
        engine = HFGenerationEngine(
            config["model"]["name_or_path"],
            dtype=config["model"].get("dtype", "bfloat16"),
        )
    elif args.engine == "vllm-server":
        engine = VLLMServerEngine(
            config["model"]["name_or_path"],
            base_url=config.get("vllm", {}).get("base_url", "http://localhost:8000"),
        )
    else:
        engine = VLLMGenerationEngine(config["model"]["name_or_path"], **config.get("vllm", {}))
    metrics = MathEvaluator(engine, generation).evaluate(examples)
    print(json.dumps(metrics.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

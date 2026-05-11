from __future__ import annotations

from dataclasses import dataclass, field

from src.data.math_datasets import MathExample
from src.inference.base import GenerationConfig, GenerationEngine
from src.rewards.math_rewards import math_reward

import torch


def gather_token_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    target_ids = input_ids[:, 1:]
    target_logits = torch.gather(logits, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    log_normalizers = torch.logsumexp(logits, dim=-1)
    return target_logits - log_normalizers


@dataclass
class RolloutSample:
    prompt: str
    response: str
    policy_step: int = 0
    prompt_ids: list[int] = field(default_factory=list)
    response_ids: list[int] = field(default_factory=list)
    old_logprobs: list[float] = field(default_factory=list)
    ref_logprobs: list[float] = field(default_factory=list)
    reward: float = 0.0
    reward_info: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


class RolloutWorker:
    def __init__(self, engine: GenerationEngine, generation_config: GenerationConfig):
        self.engine = engine
        self.generation_config = generation_config

    def rollout(self, examples: list[MathExample]) -> list[RolloutSample]:
        generations = self.engine.generate([example.prompt for example in examples], self.generation_config)
        samples: list[RolloutSample] = []
        for idx, generation in enumerate(generations):
            example = examples[idx // self.generation_config.n]
            reward = math_reward(generation.text, example.answer)
            samples.append(
                RolloutSample(
                    prompt=example.prompt,
                    response=generation.text,
                    response_ids=generation.completion_token_ids,
                    old_logprobs=generation.completion_logprobs,
                    reward=reward.reward,
                    reward_info={"format_reward": reward.format_reward, "answer_reward": reward.answer_reward},
                    metadata={"dataset": example.dataset, **example.metadata},
                )
            )
        return samples

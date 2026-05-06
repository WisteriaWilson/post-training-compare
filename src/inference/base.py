from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    n: int = 1 #response per prompt


@dataclass(frozen=True)
class Generation:
    prompt: str
    text: str
    token_count: int | None = None #number of tokens in response
    latency_s: float | None = None #time of generate response
    completion_token_ids: list[int] = field(default_factory=list)
    completion_logprobs: list[float] = field(default_factory=list)


class GenerationEngine(Protocol):
    def generate(self, prompts: list[str], config: GenerationConfig) -> list[Generation]:
        ...

from __future__ import annotations

import json
import time
from urllib import request

from src.inference.base import Generation, GenerationConfig


def _parse_completion_trace(choice: dict, choice_idx: int) -> tuple[list[int], list[float]]:
    token_ids = choice.get("token_ids")
    if not isinstance(token_ids, list) or not all(isinstance(token_id, int) for token_id in token_ids):
        raise RuntimeError(
            "vLLM response is missing completion token ids. Start vLLM with support for "
            "`return_token_ids`, or use a vLLM version that exposes token ids on /v1/completions."
        )

    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict):
        raise RuntimeError(
            f"vLLM choice {choice_idx} is missing logprobs. The rollout request requires `logprobs`."
        )
    token_logprobs = logprobs.get("token_logprobs")
    if not isinstance(token_logprobs, list):
        raise RuntimeError(
            f"vLLM choice {choice_idx} is missing token_logprobs. The rollout request requires sampled token logprobs."
        )
    if len(token_ids) != len(token_logprobs):
        raise RuntimeError(
            f"vLLM choice {choice_idx} returned {len(token_ids)} token ids but "
            f"{len(token_logprobs)} token logprobs."
        )

    completion_logprobs: list[float] = []
    for token_idx, logprob in enumerate(token_logprobs):
        if logprob is None:
            raise RuntimeError(f"vLLM choice {choice_idx} returned null logprob at token {token_idx}.")
        completion_logprobs.append(float(logprob))
    return token_ids, completion_logprobs


class VLLMServerEngine:
    """OpenAI-compatible vLLM server client.

    Start vLLM separately, for example:
    `vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000`.
    """

    def __init__(self, model: str, base_url: str = "http://localhost:8000"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, prompts: list[str], config: GenerationConfig) -> list[Generation]:
        payload = {
            "model": self.model,
            "prompt": prompts,
            "max_tokens": config.max_new_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "n": config.n,
            "logprobs": 1,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            f"{self.base_url}/v1/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        with request.urlopen(req, timeout=3600) as response:
            data = json.loads(response.read().decode("utf-8"))
        elapsed = time.perf_counter() - started
        choices = data.get("choices", [])
        expected_choices = len(prompts) * config.n
        if len(choices) != expected_choices:
            raise RuntimeError(f"vLLM returned {len(choices)} choices, expected {expected_choices}.")
        expanded_prompts = [prompt for prompt in prompts for _ in range(config.n)]
        generations: list[Generation] = []
        for choice_idx, (prompt, choice) in enumerate(zip(expanded_prompts, choices, strict=True)):
            token_ids, token_logprobs = _parse_completion_trace(choice, choice_idx)
            generations.append(
                Generation(
                    prompt=prompt,
                    text=choice.get("text", ""),
                    token_count=len(token_ids),
                    latency_s=elapsed / max(len(choices), 1),
                    completion_token_ids=token_ids,
                    completion_logprobs=token_logprobs,
                )
            )
        return generations

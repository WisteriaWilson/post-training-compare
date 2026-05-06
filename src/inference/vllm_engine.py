from __future__ import annotations

from src.inference.base import Generation, GenerationConfig


class VLLMGenerationEngine:
    """Thin optional vLLM wrapper for Linux CUDA rollout/eval hosts."""

    def __init__(self, model_name_or_path: str, tensor_parallel_size: int = 1, **kwargs):
        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError("vLLM is not installed. Install it on a Linux CUDA host with `pip install vllm`.") from exc
        self._llm = LLM(model=model_name_or_path, tensor_parallel_size=tensor_parallel_size, **kwargs)

    def generate(self, prompts: list[str], config: GenerationConfig) -> list[Generation]:
        from vllm import SamplingParams

        outputs = self._llm.generate(
            prompts,
            SamplingParams(n=config.n, temperature=config.temperature, top_p=config.top_p, max_tokens=config.max_new_tokens),
        )
        generations: list[Generation] = []
        for output in outputs:
            for completion in output.outputs:
                generations.append(Generation(output.prompt, completion.text, len(completion.token_ids)))
        return generations

from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.inference.base import Generation, GenerationConfig


class HFGenerationEngine:
    def __init__(self, model_name_or_path: str, dtype: str = "bfloat16", device: str | None = None):
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype_map.get(dtype, torch.bfloat16),
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(self, prompts: list[str], config: GenerationConfig) -> list[Generation]:
        started = time.perf_counter()
        expanded = [prompt for prompt in prompts for _ in range(config.n)]
        inputs = self.tokenizer(expanded, return_tensors="pt", padding=True).to(self.device)
        outputs = self.model.generate(
            **inputs,
            do_sample=config.temperature > 0,
            temperature=config.temperature if config.temperature > 0 else None,
            top_p=config.top_p,
            max_new_tokens=config.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        prompt_len = inputs["input_ids"].shape[1]
        latency = time.perf_counter() - started
        return [
            Generation(prompt, self.tokenizer.decode(ids[prompt_len:], skip_special_tokens=True), int(ids[prompt_len:].numel()), latency / max(len(expanded), 1))
            for prompt, ids in zip(expanded, outputs, strict=True)
        ]

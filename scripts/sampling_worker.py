from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.inference.base import GenerationConfig
from src.rewards.math_rewards import math_reward
from src.rollout.rollout_worker import gather_token_logprobs


def _dtype_from_name(name: str) -> torch.dtype:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    return dtype_map.get(name, torch.bfloat16)


def _trim_generated_ids(token_ids: list[int], pad_token_id: int | None) -> list[int]:
    if pad_token_id is None:
        return token_ids
    end = len(token_ids)
    while end > 0 and token_ids[end - 1] == pad_token_id:
        end -= 1
    return token_ids[:end]


class HFSamplingService:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        model_config = config["model"]
        rollout_config = config.get("rollout", {})
        self.model_name_or_path = model_config["name_or_path"]
        self.dtype = _dtype_from_name(model_config.get("dtype", "bfloat16"))
        self.device = torch.device(
            rollout_config.get("sampling_device")
            or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            padding_side="left",
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval().requires_grad_(False)
        self.rollout_count = 0

    def reload_checkpoint(self, checkpoint_path: str | Path) -> None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Policy checkpoint does not exist: {path}")
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def rollout(self, examples: list[dict[str, Any]], generation_config: GenerationConfig) -> list[dict[str, Any]]:
        prompts = [example["prompt"] for example in examples]
        expanded_examples = [
            example
            for example in examples
            for _ in range(generation_config.n)
        ]
        expanded_prompts = [
            prompt
            for prompt in prompts
            for _ in range(generation_config.n)
        ]
        encoded_prompts = self.tokenizer(
            expanded_prompts,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        outputs = self.model.generate(
            **encoded_prompts,
            do_sample=generation_config.temperature > 0,
            temperature=generation_config.temperature if generation_config.temperature > 0 else None,
            top_p=generation_config.top_p,
            max_new_tokens=generation_config.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        prompt_width = encoded_prompts["input_ids"].shape[1]
        prompt_id_rows: list[list[int]] = []
        response_id_rows: list[list[int]] = []
        for row_idx, output_ids in enumerate(outputs):
            prompt_ids = encoded_prompts["input_ids"][row_idx]
            prompt_mask = encoded_prompts["attention_mask"][row_idx].bool()
            prompt_id_rows.append(prompt_ids[prompt_mask].tolist())
            response_ids = output_ids[prompt_width:].tolist()
            response_id_rows.append(_trim_generated_ids(response_ids, self.tokenizer.pad_token_id))

        old_logprob_rows = self._completion_logprobs(prompt_id_rows, response_id_rows)
        samples: list[dict[str, Any]] = []
        for idx, (example, prompt_ids, response_ids, old_logprobs) in enumerate(
            zip(expanded_examples, prompt_id_rows, response_id_rows, old_logprob_rows, strict=True)
        ):
            response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            reward = math_reward(response_text, str(example["answer"]))
            samples.append(
                {
                    "prompt": example["prompt"],
                    "response": response_text,
                    "prompt_ids": prompt_ids,
                    "response_ids": response_ids,
                    "old_logprobs": old_logprobs,
                    "reward": reward.reward,
                    "reward_info": {
                        "format_reward": reward.format_reward,
                        "answer_reward": reward.answer_reward,
                    },
                    "metadata": {
                        "dataset": example.get("dataset"),
                        "sample_index": idx,
                        **example.get("metadata", {}),
                    },
                }
            )
        self.rollout_count += 1
        rewards = [sample["reward"] for sample in samples]
        reward_mean = sum(rewards) / max(len(rewards), 1)
        print(
            f"Sampling rollout {self.rollout_count}, "
            f"batch_size: {len(samples)}, "
            f"reward_mean: {reward_mean:.4f}, "
            f"rewards: {rewards}",
            flush=True,
        )
        return samples

    def _completion_logprobs(
        self,
        prompt_id_rows: list[list[int]],
        response_id_rows: list[list[int]],
    ) -> list[list[float]]:
        whole_rows = [
            prompt_ids + response_ids
            for prompt_ids, response_ids in zip(prompt_id_rows, response_id_rows, strict=True)
        ]
        max_len = max(len(row) for row in whole_rows)
        batch_size = len(whole_rows)
        input_ids = torch.full(
            (batch_size, max_len),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=self.device)
        prompt_lengths: list[int] = []
        for row_idx, (whole_ids, response_ids) in enumerate(
            zip(whole_rows, response_id_rows, strict=True)
        ):
            start = max_len - len(whole_ids)
            input_ids[row_idx, start:] = torch.tensor(whole_ids, dtype=torch.long, device=self.device)
            attention_mask[row_idx, start:] = 1
            prompt_lengths.append(max_len - len(response_ids))

        token_logprobs = gather_token_logprobs(self.model, input_ids, attention_mask)
        completion_logprobs: list[list[float]] = []
        for row_idx, response_ids in enumerate(response_id_rows):
            start = prompt_lengths[row_idx] - 1
            end = start + len(response_ids)
            completion_logprobs.append(token_logprobs[row_idx, start:end].float().cpu().tolist())
        return completion_logprobs


class SamplingRequestHandler(BaseHTTPRequestHandler):
    service: HFSamplingService

    def do_GET(self) -> None:
        if self.path != "/health":
            self._write_json({"error": "not found"}, status=404)
            return
        self._write_json({"status": "ok"})

    def do_POST(self) -> None:
        try:
            payload = self._read_json()
            if self.path == "/rollout":
                generation_config = GenerationConfig(**payload["generation"])
                started = time.perf_counter()
                samples = self.service.rollout(payload["examples"], generation_config)
                self._write_json(
                    {
                        "samples": samples,
                        "latency_s": time.perf_counter() - started,
                    }
                )
                return
            if self.path == "/reload":
                self.service.reload_checkpoint(payload["checkpoint_path"])
                self._write_json({"status": "ok"})
                return
            self._write_json({"error": "not found"}, status=404)
        except Exception as exc:
            self._write_json({"error": str(exc)}, status=500)

    def _read_json(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        return json.loads(body.decode("utf-8"))

    def _write_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with Path(args.config).open("r", encoding="utf-8-sig") as f:
        config = yaml.safe_load(f)

    rollout_config = config.get("rollout", {})
    host = rollout_config.get("host", "127.0.0.1")
    port = int(rollout_config.get("port", 8765))
    SamplingRequestHandler.service = HFSamplingService(config)
    server = HTTPServer((host, port), SamplingRequestHandler)
    print(f"HF sampling worker listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()

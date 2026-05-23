from __future__ import annotations

import argparse
from collections import deque
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.math_datasets import MathExample, load_math_dataset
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
        self.ref_model_name_or_path = model_config.get("ref_name_or_path", self.model_name_or_path)
        self.dtype = _dtype_from_name(model_config.get("dtype", "bfloat16"))
        self.device = torch.device(
            rollout_config.get("sampling_device")
            or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        eval_config = config.get("eval", {})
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
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            self.ref_model_name_or_path,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",
        ).to(self.device)
        self.ref_model.eval().requires_grad_(False)
        self.rollout_count = 0
        self.current_policy_step = int(rollout_config.get("initial_policy_step", 0))
        self.async_enabled = bool(rollout_config.get("async_enabled", False))
        self.prefetch_batches = max(1, int(rollout_config.get("prefetch_batches", 2)))
        self.max_staleness_steps = int(rollout_config.get("max_staleness_steps", 10))
        self.latest_requested_train_step = 0
        self._model_lock = threading.Lock()
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._async_thread: threading.Thread | None = None
        self._async_generation_config: GenerationConfig | None = None
        self._async_prompt_count = 0
        self._async_cursor = 0
        self._async_queue: deque[list[dict[str, Any]]] = deque()
        self._async_error: Exception | None = None
        self._async_examples: list[MathExample] = []
        self.eval_enabled = bool(eval_config.get("enabled", False))
        self.eval_batch_size = max(1, int(eval_config.get("batch_size", 20)))
        self.eval_examples: list[MathExample] = []
        self.eval_generation_config = GenerationConfig(
            max_new_tokens=int(
                eval_config.get(
                    "max_new_tokens",
                    config.get("generation", {}).get("max_new_tokens", 512),
                )
            ),
            temperature=0.0,
            top_p=1.0,
            n=1,
        )
        self._eval_lock = threading.Lock()
        self._eval_thread: threading.Thread | None = None
        self._eval_results: deque[dict[str, float | int]] = deque()
        self._eval_error: str | None = None
        if self.async_enabled:
            self._async_examples = load_math_dataset(
                config["dataset"]["name"],
                split=config["dataset"].get("split", "train"),
                limit=config["dataset"].get("limit"),
                tokenizer=self.tokenizer,
                path=config["dataset"].get("path"),
                subset=config["dataset"].get("subset"),
            )
            if not self._async_examples:
                raise ValueError("async sampling requires a non-empty dataset")
        if self.eval_enabled:
            dataset_config = config["dataset"]
            self.eval_examples = load_math_dataset(
                dataset_config["name"],
                split=eval_config.get("split", "test"),
                limit=eval_config.get("num_questions", 100),
                tokenizer=self.tokenizer,
                path=eval_config.get("path", dataset_config.get("path")),
                subset=eval_config.get("subset", dataset_config.get("subset")),
            )
            if not self.eval_examples:
                raise ValueError("eval requires a non-empty dataset")

    def reload_checkpoint(self, checkpoint_path: str | Path, policy_step: int | None = None) -> None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Policy checkpoint does not exist: {path}")
        with self._model_lock:
            state_dict = torch.load(path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            self.model.eval().requires_grad_(False)
            if policy_step is not None:
                self.current_policy_step = int(policy_step)
        with self._condition:
            self._condition.notify_all()

    @torch.no_grad()
    def rollout(self, examples: list[dict[str, Any]], generation_config: GenerationConfig) -> list[dict[str, Any]]:
        with self._model_lock:
            policy_step = self.current_policy_step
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

            old_logprob_rows = self._completion_logprobs(self.model, prompt_id_rows, response_id_rows)
            ref_logprob_rows = self._completion_logprobs(self.ref_model, prompt_id_rows, response_id_rows)
        samples: list[dict[str, Any]] = []
        for idx, (example, prompt_ids, response_ids, old_logprobs, ref_logprobs) in enumerate(
            zip(
                expanded_examples,
                prompt_id_rows,
                response_id_rows,
                old_logprob_rows,
                ref_logprob_rows,
                strict=True,
            )
        ):
            response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            reward = math_reward(response_text, str(example["answer"]))
            samples.append(
                {
                    "prompt": example["prompt"],
                    "response": response_text,
                    "policy_step": policy_step,
                    "prompt_ids": prompt_ids,
                    "response_ids": response_ids,
                    "old_logprobs": old_logprobs,
                    "ref_logprobs": ref_logprobs,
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
            f"policy_step: {policy_step}, "
            f"reward_mean: {reward_mean:.4f}, "
            f"rewards: {rewards}",
            flush=True,
        )
        return samples

    def start_eval_async(self) -> dict[str, Any]:
        if not self.eval_enabled:
            raise RuntimeError("eval is disabled")
        with self._eval_lock:
            if self._eval_thread is not None and self._eval_thread.is_alive():
                return {
                    "started": False,
                    "running": True,
                    "queued_results": len(self._eval_results),
                }
            self._eval_error = None
            self._eval_thread = threading.Thread(target=self._eval_loop, daemon=True)
            self._eval_thread.start()
            return {
                "started": True,
                "running": True,
                "queued_results": len(self._eval_results),
            }

    def pop_eval_result(self) -> dict[str, Any]:
        with self._eval_lock:
            if self._eval_results:
                return {"ready": True, "metrics": self._eval_results.popleft()}
            if self._eval_error is not None:
                error = self._eval_error
                self._eval_error = None
                return {"ready": True, "error": error}
            running = self._eval_thread is not None and self._eval_thread.is_alive()
            return {"ready": False, "running": running}

    def _eval_loop(self) -> None:
        try:
            metrics = self.evaluate()
            with self._eval_lock:
                self._eval_results.append(metrics)
        except Exception as exc:
            with self._eval_lock:
                self._eval_error = str(exc)

    @torch.no_grad()
    def evaluate(self) -> dict[str, float | int]:
        if not self.eval_enabled:
            raise RuntimeError("eval is disabled")
        started = time.perf_counter()
        reward_sum = 0.0
        answer_correct = 0
        format_correct = 0
        response_token_sum = 0
        total_examples = len(self.eval_examples)
        with self._model_lock:
            policy_step = self.current_policy_step
            for start in range(0, total_examples, self.eval_batch_size):
                examples = self.eval_examples[start : start + self.eval_batch_size]
                encoded_prompts = self.tokenizer(
                    [example.prompt for example in examples],
                    return_tensors="pt",
                    padding=True,
                ).to(self.device)
                outputs = self.model.generate(
                    **encoded_prompts,
                    do_sample=False,
                    max_new_tokens=self.eval_generation_config.max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                prompt_width = encoded_prompts["input_ids"].shape[1]
                for example, output_ids in zip(examples, outputs, strict=True):
                    response_ids = _trim_generated_ids(
                        output_ids[prompt_width:].tolist(),
                        self.tokenizer.pad_token_id,
                    )
                    response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
                    reward = math_reward(response_text, example.answer)
                    reward_sum += reward.reward
                    answer_correct += int(reward.answer_reward > 0)
                    format_correct += int(reward.format_reward > 0)
                    response_token_sum += len(response_ids)
        total = max(total_examples, 1)
        elapsed = max(time.perf_counter() - started, 1e-9)
        metrics: dict[str, float | int] = {
            "reward_mean": reward_sum / total,
            "answer_accuracy": answer_correct / total,
            "format_accuracy": format_correct / total,
            "avg_response_len": response_token_sum / total,
            "tokens_per_second": response_token_sum / elapsed if response_token_sum else 0.0,
            "total_examples": total_examples,
            "policy_step": policy_step,
        }
        print(
            f"Sampling eval, "
            f"batch_size: {self.eval_batch_size}, "
            f"total_examples: {total_examples}, "
            f"policy_step: {policy_step}, "
            f"reward_mean: {metrics['reward_mean']:.4f}, "
            f"answer_accuracy: {metrics['answer_accuracy']:.4f}, "
            f"format_accuracy: {metrics['format_accuracy']:.4f}",
            flush=True,
        )
        return metrics

    def configure_async_sampler(
        self,
        train_step: int,
        prompt_count: int,
        generation_config: GenerationConfig,
    ) -> None:
        if not self.async_enabled:
            raise RuntimeError("async rollout is disabled")
        if len(self._async_examples) < prompt_count:
            raise ValueError(
                f"dataset has {len(self._async_examples)} examples, "
                f"but async rollout needs {prompt_count} prompts per batch"
            )
        with self._condition:
            changed = (
                self._async_prompt_count != prompt_count
                or self._async_generation_config != generation_config
            )
            self.latest_requested_train_step = max(self.latest_requested_train_step, int(train_step))
            self._async_prompt_count = prompt_count
            self._async_generation_config = generation_config
            if changed:
                self._async_queue.clear()
            if self._async_thread is None or not self._async_thread.is_alive():
                self._async_error = None
                self._async_thread = threading.Thread(target=self._async_loop, daemon=True)
                self._async_thread.start()
            self._condition.notify_all()

    def next_async_rollout(
        self,
        train_step: int,
        prompt_count: int,
        generation_config: GenerationConfig,
        timeout_s: float,
    ) -> list[dict[str, Any]]:
        self.configure_async_sampler(train_step, prompt_count, generation_config)
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                if self._async_error is not None:
                    raise RuntimeError(f"async sampling failed: {self._async_error}")
                while self._async_queue:
                    samples = self._async_queue.popleft()
                    if self._samples_are_stale(samples, train_step):
                        continue
                    return samples
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out waiting for async rollout samples")
                self._condition.wait(min(1.0, remaining))

    def _async_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                with self._condition:
                    while not self._stop_event.is_set():
                        ready = self._async_generation_config is not None and self._async_prompt_count > 0
                        too_stale = self._policy_is_too_stale_locked(self.latest_requested_train_step)
                        if ready and not too_stale:
                            generation_config = self._async_generation_config
                            prompt_count = self._async_prompt_count
                            examples = self._next_async_examples_locked(prompt_count)
                            break
                        self._condition.wait(0.5)
                    else:
                        return
                assert generation_config is not None
                samples = self.rollout(examples, generation_config)
                with self._condition:
                    if len(self._async_queue) >= self.prefetch_batches:
                        self._async_queue.popleft()
                    self._async_queue.append(samples)
                    self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._async_error = exc
                self._condition.notify_all()

    def _next_async_examples_locked(self, prompt_count: int) -> list[dict[str, Any]]:
        examples = [
            self._async_examples[(self._async_cursor + idx) % len(self._async_examples)]
            for idx in range(prompt_count)
        ]
        self._async_cursor = (self._async_cursor + prompt_count) % len(self._async_examples)
        return [
            {
                "prompt": example.prompt,
                "answer": example.answer,
                "dataset": example.dataset,
                "metadata": example.metadata,
            }
            for example in examples
        ]

    def _samples_are_stale(self, samples: list[dict[str, Any]], train_step: int) -> bool:
        if self.max_staleness_steps < 0:
            return False
        policy_step = min(int(sample.get("policy_step", 0)) for sample in samples)
        return int(train_step) - policy_step > self.max_staleness_steps

    def _policy_is_too_stale_locked(self, train_step: int) -> bool:
        if self.max_staleness_steps < 0:
            return False
        return int(train_step) - self.current_policy_step > self.max_staleness_steps

    def _completion_logprobs(
        self,
        model,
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

        token_logprobs = gather_token_logprobs(model, input_ids, attention_mask)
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
            if self.path == "/next":
                generation_config = GenerationConfig(**payload["generation"])
                started = time.perf_counter()
                samples = self.service.next_async_rollout(
                    train_step=int(payload["train_step"]),
                    prompt_count=int(payload["prompt_count"]),
                    generation_config=generation_config,
                    timeout_s=float(payload.get("timeout_s", 3600)),
                )
                self._write_json(
                    {
                        "samples": samples,
                        "latency_s": time.perf_counter() - started,
                    }
                )
                return
            if self.path == "/reload":
                self.service.reload_checkpoint(payload["checkpoint_path"], payload.get("policy_step"))
                self._write_json({"status": "ok"})
                return
            if self.path == "/eval":
                started = time.perf_counter()
                metrics = self.service.evaluate()
                self._write_json(
                    {
                        "metrics": metrics,
                        "latency_s": time.perf_counter() - started,
                    }
                )
                return
            if self.path == "/eval_async":
                status = self.service.start_eval_async()
                self._write_json(status)
                return
            if self.path == "/eval_result":
                self._write_json(self.service.pop_eval_result())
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
    server = ThreadingHTTPServer((host, port), SamplingRequestHandler)
    print(f"HF sampling worker listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()

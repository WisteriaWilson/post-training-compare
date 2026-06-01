from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import request

import torch
import torch.distributed as dist
import yaml
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.algorithms.losses import get_loss_fn, normalize_rewards
from src.data.math_datasets import MathExample, load_math_dataset
from src.inference.base import GenerationConfig
from src.rollout.rollout_worker import RolloutSample, gather_token_logprobs


@dataclass(frozen=True)
class RLTrainingConfig:
    model_name_or_path: str
    algorithm: str = "grpo"
    group_size: int = 4
    reward_normalization: str = "group"
    clip_epsilon: float = 0.2
    kl_beta: float = 0.04
    learning_rate: float = 1e-6
    lr_scheduler: str | None = None
    min_learning_rate: float = 0.0
    max_steps: int = 1000
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    gradient_accumulation_steps: int = 1
    distributed_backend: str | None = None


class CustomRLTrainer:
    """Minimal custom RL trainer skeleton for inspectable post-training loops."""

    def __init__(self, config: RLTrainingConfig):
        self.config = config
        kwargs_handlers = []
        if config.distributed_backend:
            kwargs_handlers.append(InitProcessGroupKwargs(backend=config.distributed_backend))
        self.accelerator = Accelerator(
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            kwargs_handlers=kwargs_handlers,
        )
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        dtype = dtype_map.get(config.dtype, torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(config.model_name_or_path, torch_dtype=dtype)
        if config.gradient_checkpointing:
            self.model.config.use_cache = False
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        lr_scheduler_name = config.lr_scheduler.lower() if config.lr_scheduler else None
        self.optimizer_steps = max(
            1,
            (config.max_steps + config.gradient_accumulation_steps - 1)
            // config.gradient_accumulation_steps,
        )
        if lr_scheduler_name in (None, "", "constant"):
            self.lr_scheduler_name = None
        elif lr_scheduler_name == "cosine":
            self.lr_scheduler_name = "cosine"
        else:
            raise ValueError(f"Unsupported lr_scheduler: {config.lr_scheduler}")
        self.optimizer_step = 0
        self.model, self.optimizer = self.accelerator.prepare(
            self.model,
            self.optimizer,
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.loss_fn = get_loss_fn(config.algorithm)

    def base_optimizer(self):
        return getattr(self.optimizer, "optimizer", self.optimizer)

    def current_learning_rate(self) -> float:
        return float(self.base_optimizer().param_groups[0]["lr"])

    def update_learning_rate(self) -> None:
        if self.lr_scheduler_name != "cosine":
            return
        progress = min(self.optimizer_step / self.optimizer_steps, 1.0)
        learning_rate = self.config.min_learning_rate + 0.5 * (
            self.config.learning_rate - self.config.min_learning_rate
        ) * (1.0 + math.cos(math.pi * progress))
        for param_group in self.base_optimizer().param_groups:
            param_group["lr"] = learning_rate

    def train_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_lengths: torch.Tensor,
        old_logprobs: torch.Tensor,
        ref_logprobs: torch.Tensor,
        rewards: torch.Tensor,
    ) -> dict[str, float]:
        self.model.train()
        learning_rate = self.current_learning_rate()
        with self.accelerator.accumulate(self.model):
            new_logprobs = gather_token_logprobs(self.model, input_ids, attention_mask)
            advantages = normalize_rewards(
                rewards.to(new_logprobs.device),
                group_size=self.config.group_size,
                mode=self.config.reward_normalization,  # type: ignore[arg-type]
            )
            output = self.loss_fn(
                old_logprobs=old_logprobs.to(new_logprobs.device),
                ref_logprobs=ref_logprobs.to(new_logprobs.device),
                new_logprobs=new_logprobs,
                attention_mask=attention_mask,
                prompt_lengths=prompt_lengths,
                advantages=advantages,
                clip_epsilon=self.config.clip_epsilon,
                kl_beta=self.config.kl_beta,
            )
            self.accelerator.backward(output.loss)
            if self.accelerator.sync_gradients:
                self.optimizer.step()
                if not getattr(self.optimizer, "step_was_skipped", False):
                    self.optimizer_step += 1
                    self.update_learning_rate()
                self.optimizer.zero_grad(set_to_none=True)
        return {
            "loss": float(output.loss.detach().cpu()),
            "kl_ref": float(output.approx_kl.cpu()),
            "clip_ratio": float(output.clip_ratio.cpu()),
            "mean_ratio": float(output.mean_ratio.cpu()),
            "reward_mean": float(rewards.detach().float().mean().cpu()),
            "reward_min": float(rewards.detach().float().min().cpu()),
            "reward_max": float(rewards.detach().float().max().cpu()),
            "lr": learning_rate,
            "advantages_mean": float(advantages.detach().float().mean().cpu()),
            "advantages_std": float(advantages.detach().float().std(unbiased=False).cpu()),
        }

    def save_policy_checkpoint(self, checkpoint_dir: Path, step: int, checkpoint_name: str | None = None) -> Path:
        path = checkpoint_dir / (checkpoint_name or f"step-{step}") / "pytorch_model.bin"
        if self.accelerator.is_main_process:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.accelerator.wait_for_everyone()
        state_dict = self.accelerator.get_state_dict(self.model)
        self.accelerator.save(state_dict, path)
        self.accelerator.wait_for_everyone()
        return path


def _rollout_url(rollout_config: dict[str, Any], route: str) -> str:
    host = rollout_config.get("host", "127.0.0.1")
    port = int(rollout_config.get("port", 8765))
    return f"http://{host}:{port}{route}"


def _post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout_s) as response:
        data = json.loads(response.read().decode("utf-8"))
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def request_rollout(
    rollout_config: dict[str, Any],
    examples: list[MathExample],
    generation_config: GenerationConfig,
) -> list[RolloutSample]:
    timeout_s = float(rollout_config.get("request_timeout_s", 3600))
    payload = {
        "examples": [
            {
                "prompt": example.prompt,
                "answer": example.answer,
                "dataset": example.dataset,
                "metadata": example.metadata,
            }
            for example in examples
        ],
        "generation": generation_config.__dict__,
    }
    data = _post_json(_rollout_url(rollout_config, "/rollout"), payload, timeout_s)
    return [RolloutSample(**sample) for sample in data["samples"]]


def request_async_rollout(
    rollout_config: dict[str, Any],
    train_step: int,
    prompt_count: int,
    generation_config: GenerationConfig,
) -> list[RolloutSample]:
    timeout_s = float(rollout_config.get("request_timeout_s", 3600))
    max_staleness_steps = int(rollout_config.get("max_staleness_steps", 10))
    payload = {
        "train_step": train_step,
        "prompt_count": prompt_count,
        "generation": generation_config.__dict__,
        "timeout_s": timeout_s,
    }
    while True:
        data = _post_json(_rollout_url(rollout_config, "/next"), payload, timeout_s)
        samples = [RolloutSample(**sample) for sample in data["samples"]]
        if not samples_are_stale(samples, train_step, max_staleness_steps):
            return samples


def reload_sampling_worker(
    rollout_config: dict[str, Any],
    checkpoint_path: Path,
    policy_step: int | None = None,
) -> None:
    timeout_s = float(rollout_config.get("request_timeout_s", 3600))
    payload = {"checkpoint_path": str(checkpoint_path)}
    if policy_step is not None:
        payload["policy_step"] = policy_step
    _post_json(
        _rollout_url(rollout_config, "/reload"),
        payload,
        timeout_s,
    )


def start_eval_async(
    rollout_config: dict[str, Any],
    eval_config: dict[str, Any],
) -> dict[str, Any]:
    timeout_s = float(
        eval_config.get("request_timeout_s", rollout_config.get("request_timeout_s", 3600))
    )
    return _post_json(_rollout_url(rollout_config, "/eval_async"), {}, timeout_s)


def request_eval_result(
    rollout_config: dict[str, Any],
    eval_config: dict[str, Any],
) -> dict[str, float | int] | None:
    timeout_s = float(
        eval_config.get("request_timeout_s", rollout_config.get("request_timeout_s", 3600))
    )
    data = _post_json(_rollout_url(rollout_config, "/eval_result"), {}, timeout_s)
    if not data.get("ready", False):
        return None
    return data["metrics"]


def next_prompt_batch(
    examples: list[MathExample],
    cursor: int,
    batch_size: int,
) -> tuple[list[MathExample], int]:
    batch = [examples[(cursor + idx) % len(examples)] for idx in range(batch_size)]
    return batch, (cursor + batch_size) % len(examples)


def scatter_rank_samples(
    samples: list[RolloutSample] | None,
    prompts_per_rank: int,
    group_size: int,
    rank: int,
    world_size: int,
) -> list[RolloutSample]:
    if world_size == 1:
        return samples or []
    output: list[list[RolloutSample] | None] = [None]
    if rank == 0:
        assert samples is not None
        chunks = []
        for dst_rank in range(world_size):
            start = dst_rank * prompts_per_rank * group_size
            end = start + prompts_per_rank * group_size
            chunks.append(samples[start:end])
    else:
        chunks = None
    dist.scatter_object_list(output, chunks, src=0)
    return output[0] or []


def collate_rollout_samples(
    samples: list[RolloutSample],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not samples:
        raise ValueError("Cannot collate an empty rollout batch")
    whole_rows = [sample.prompt_ids + sample.response_ids for sample in samples]
    max_len = max(len(row) for row in whole_rows)
    input_ids = torch.full((len(samples), max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(samples), max_len), dtype=torch.long, device=device)
    old_logprobs = torch.zeros((len(samples), max_len - 1), dtype=torch.float32, device=device)
    ref_logprobs = torch.zeros((len(samples), max_len - 1), dtype=torch.float32, device=device)
    prompt_lengths = torch.zeros(len(samples), dtype=torch.long, device=device)
    rewards = torch.tensor([sample.reward for sample in samples], dtype=torch.float32, device=device)

    for row_idx, (sample, whole_ids) in enumerate(zip(samples, whole_rows, strict=True)):
        if len(sample.response_ids) != len(sample.old_logprobs):
            raise ValueError(
                "response_ids and old_logprobs must have identical lengths "
                f"for sample {row_idx}: {len(sample.response_ids)} != {len(sample.old_logprobs)}"
            )
        if len(sample.response_ids) != len(sample.ref_logprobs):
            raise ValueError(
                "response_ids and ref_logprobs must have identical lengths "
                f"for sample {row_idx}: {len(sample.response_ids)} != {len(sample.ref_logprobs)}"
            )
        start = max_len - len(whole_ids)
        input_ids[row_idx, start:] = torch.tensor(whole_ids, dtype=torch.long, device=device)
        attention_mask[row_idx, start:] = 1
        prompt_length = start + len(sample.prompt_ids)
        prompt_lengths[row_idx] = prompt_length
        logprob_start = prompt_length - 1
        logprob_end = logprob_start + len(sample.old_logprobs)
        if sample.old_logprobs:
            old_logprobs[row_idx, logprob_start:logprob_end] = torch.tensor(
                sample.old_logprobs,
                dtype=torch.float32,
                device=device,
            )
        if sample.ref_logprobs:
            ref_logprobs[row_idx, logprob_start:logprob_end] = torch.tensor(
                sample.ref_logprobs,
                dtype=torch.float32,
                device=device,
            )
    return input_ids, attention_mask, prompt_lengths, old_logprobs, ref_logprobs, rewards


def avg_response_len(samples: list[RolloutSample]) -> float:
    if not samples:
        return 0.0
    return sum(len(sample.response_ids) for sample in samples) / len(samples)


def min_policy_step(samples: list[RolloutSample]) -> int:
    if not samples:
        return 0
    return min(sample.policy_step for sample in samples)


def samples_are_stale(samples: list[RolloutSample], train_step: int, max_staleness_steps: int) -> bool:
    if max_staleness_steps < 0:
        return False
    return train_step - min_policy_step(samples) > max_staleness_steps


def mean_metrics(trainer: CustomRLTrainer, metrics: dict[str, float]) -> dict[str, float]:
    values = torch.tensor(
        [
            metrics["loss"],
            metrics["kl_ref"],
            metrics["clip_ratio"],
            metrics["mean_ratio"],
            metrics["reward_mean"],
            metrics["lr"],
            metrics["advantages_mean"],
            metrics["advantages_std"],
            metrics["avg_response_len"],
        ],
        dtype=torch.float32,
        device=trainer.accelerator.device,
    )
    gathered = trainer.accelerator.gather_for_metrics(values)
    gathered = gathered.view(-1, 9)
    means = gathered.mean(dim=0).cpu().tolist()
    return {
        "loss": means[0],
        "kl_ref": means[1],
        "clip_ratio": means[2],
        "mean_ratio": means[3],
        "reward_mean": means[4],
        "lr": means[5],
        "advantages_mean": means[6],
        "advantages_std": means[7],
        "avg_response_len": means[8],
    }


def init_swanlab(
    config: dict[str, Any],
    config_path: str,
    is_main_process: bool,
):
    swanlab_config = config.get("tracking", {}).get("swanlab", {})
    if not is_main_process or not swanlab_config.get("enabled", False):
        return None
    try:
        import swanlab
    except ImportError as exc:
        raise RuntimeError(
            "SwanLab tracking is enabled, but `swanlab` is not installed. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc
    run_name = swanlab_config.get("experiment_name")
    return swanlab.init(
        project=swanlab_config.get("project", "llm-post-training-benchmark"),
        experiment_name=run_name,
        config={
            "config_path": config_path,
            "model": config.get("model", {}),
            "dataset": config.get("dataset", {}),
            "training": config.get("training", {}),
            "generation": config.get("generation", {}),
            "rollout": config.get("rollout", {}),
            "eval": config.get("eval", {}),
        },
    )


def log_swanlab(
    swanlab_run,
    step: int,
    metrics: dict[str, float],
) -> None:
    if swanlab_run is None:
        return
    swanlab_run.log(
        {
            "train/loss": metrics["loss"],
            "train/reward_mean": metrics["reward_mean"],
            "train/advantages_std": metrics["advantages_std"],
            "train/avg_response_len": metrics["avg_response_len"],
            "train/kl_ref": metrics["kl_ref"],
            "train/clip_ratio": metrics["clip_ratio"],
        },
        step=step,
    )


def log_lr_swanlab(
    swanlab_run,
    step: int,
    learning_rate: float,
) -> None:
    if swanlab_run is None:
        return
    swanlab_run.log({"train/lr": learning_rate}, step=step)


def log_eval_swanlab(
    swanlab_run,
    step: int,
    metrics: dict[str, float | int],
) -> None:
    if swanlab_run is None:
        return
    swanlab_run.log({f"eval/{key}": value for key, value in metrics.items()}, step=step)


def maybe_log_eval_result(
    swanlab_run,
    rollout_config: dict[str, Any],
    eval_config: dict[str, Any],
) -> None:
    metrics = request_eval_result(rollout_config, eval_config)
    if metrics is None:
        return
    eval_step = int(metrics["policy_step"])
    print(json.dumps({"step": eval_step, "eval": metrics}, ensure_ascii=False), flush=True)
    log_eval_swanlab(swanlab_run, eval_step, metrics)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with Path(args.config).open("r", encoding="utf-8-sig") as f:
        config = yaml.safe_load(f)
    training_config = config["training"]
    rollout_config = config["rollout"]
    eval_config = config.get("eval", {})
    eval_enabled = bool(eval_config.get("enabled", False))
    if rollout_config.get("engine") != "hf-sampling-worker":
        raise ValueError("custom RL training v1 requires rollout.engine: hf-sampling-worker")
    async_rollout = bool(rollout_config.get("async_enabled", False))
    max_staleness_steps = int(rollout_config.get("max_staleness_steps", 10))
    max_steps = int(training_config.get("max_steps", 1000))
    trainer_config = RLTrainingConfig(
        model_name_or_path=config["model"]["name_or_path"],
        algorithm=training_config["algorithm"],
        group_size=training_config.get("group_size", 4),
        reward_normalization=training_config.get("reward_normalization", "group"),
        clip_epsilon=float(training_config.get("clip_epsilon", 0.2)),
        kl_beta=float(training_config.get("kl_beta", 0.04)),
        learning_rate=float(training_config.get("learning_rate", 1e-6)),
        lr_scheduler=training_config.get("lr_scheduler"),
        min_learning_rate=float(training_config.get("min_learning_rate", 0.0)),
        max_steps=max_steps,
        dtype=config["model"].get("dtype", "bfloat16"),
        gradient_checkpointing=training_config.get("gradient_checkpointing", True),
        gradient_accumulation_steps=training_config.get("gradient_accumulation_steps", 1),
        distributed_backend=training_config.get("distributed_backend"),
    )
    generation_config = GenerationConfig(**config["generation"])
    if generation_config.n != trainer_config.group_size:
        raise ValueError("generation.n must match training.group_size")

    trainer = CustomRLTrainer(trainer_config)
    prompts_per_rank = int(training_config.get("prompts_per_rank", 1))
    world_size = trainer.accelerator.num_processes
    rank = trainer.accelerator.process_index
    global_prompt_count = prompts_per_rank * world_size
    logging_steps = int(training_config.get("logging_steps", 10))
    save_steps = int(training_config.get("save_steps", 100))
    sync_interval = int(rollout_config.get("old_policy_sync_interval", 0))
    if async_rollout and sync_interval <= 0 and max_staleness_steps >= 0:
        raise ValueError("async rollout with bounded staleness requires old_policy_sync_interval > 0")
    output_dir = Path(config["output_dir"])
    save_checkpoint_dir = output_dir / "checkpoints"
    policy_checkpoint_dir = Path(rollout_config.get("checkpoint_dir", output_dir / "policy_sync"))
    swanlab_run = init_swanlab(config, args.config, trainer.accelerator.is_main_process)

    examples: list[MathExample] = []
    cursor = 0
    if trainer.accelerator.is_main_process and not async_rollout:
        examples = load_math_dataset(
            config["dataset"]["name"],
            split=config["dataset"].get("split", "train"),
            limit=config["dataset"].get("limit"),
            tokenizer=trainer.tokenizer,
            path=config["dataset"].get("path"),
            subset=config["dataset"].get("subset"),
        )
        if len(examples) < global_prompt_count:
            raise ValueError(
                f"dataset has {len(examples)} examples, but one global step needs {global_prompt_count}"
            )
        print(
            f"Loaded {len(examples)} examples. world_size={world_size}, "
            f"prompts_per_rank={prompts_per_rank}, group_size={trainer_config.group_size}"
        )
    elif trainer.accelerator.is_main_process:
        print(
            f"Using async rollout worker. world_size={world_size}, "
            f"prompts_per_rank={prompts_per_rank}, group_size={trainer_config.group_size}, "
            f"max_staleness_steps={max_staleness_steps}"
        )
    if eval_enabled:
        if trainer.accelerator.is_main_process:
            start_eval_async(rollout_config, eval_config)
        trainer.accelerator.wait_for_everyone()

    for step in range(1, max_steps + 1):
        global_samples: list[RolloutSample] | None = None
        if trainer.accelerator.is_main_process:
            if async_rollout:
                global_samples = request_async_rollout(
                    rollout_config,
                    train_step=step,
                    prompt_count=global_prompt_count,
                    generation_config=generation_config,
                )
            else:
                prompt_batch, cursor = next_prompt_batch(examples, cursor, global_prompt_count)
                global_samples = request_rollout(rollout_config, prompt_batch, generation_config)
            expected_samples = global_prompt_count * trainer_config.group_size
            if len(global_samples) != expected_samples:
                raise RuntimeError(
                    f"sampling worker returned {len(global_samples)} samples, expected {expected_samples}"
                )
            if samples_are_stale(global_samples, step, max_staleness_steps):
                raise RuntimeError(
                    f"sampling worker returned stale samples from policy step "
                    f"{min_policy_step(global_samples)} for train step {step}"
                )

        if world_size > 1 and not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized for multi-rank training")
        local_samples = scatter_rank_samples(
            global_samples,
            prompts_per_rank=prompts_per_rank,
            group_size=trainer_config.group_size,
            rank=rank,
            world_size=world_size,
        )
        expected_local = prompts_per_rank * trainer_config.group_size
        if len(local_samples) != expected_local:
            raise RuntimeError(f"rank {rank} received {len(local_samples)} samples, expected {expected_local}")

        batch = collate_rollout_samples(
            local_samples,
            pad_token_id=trainer.tokenizer.pad_token_id,
            device=trainer.accelerator.device,
        )
        metrics = trainer.train_batch(*batch)
        metrics["avg_response_len"] = avg_response_len(local_samples)
        if trainer.accelerator.is_main_process:
            log_lr_swanlab(swanlab_run, step, metrics["lr"])
        print(
            f"Rank {rank} training step {step}, "
            f"batch_size: {len(local_samples)}, "
            f"policy_step: {min_policy_step(local_samples)}, "
            f"reward_mean: {metrics['reward_mean']:.2f}, "
            #f"advantages_mean: {metrics['advantages_mean']:.4f}, "
            f"advantages_std: {metrics['advantages_std']:.4f}, "
            f"avg_response_len: {metrics['avg_response_len']:.1f}, "
            f"kl_ref: {metrics['kl_ref']:.4f}",
            flush=True,
        )
        if step % logging_steps == 0:
            averaged = mean_metrics(trainer, metrics)
            if trainer.accelerator.is_main_process:
                print(json.dumps({"step": step, **averaged}, ensure_ascii=False))
                log_swanlab(swanlab_run, step, averaged)
                if eval_enabled:
                    maybe_log_eval_result(swanlab_run, rollout_config, eval_config)

        if save_steps > 0 and step % save_steps == 0:
            trainer.save_policy_checkpoint(save_checkpoint_dir, step)

        if sync_interval > 0 and step % sync_interval == 0:
            checkpoint_path = trainer.save_policy_checkpoint(policy_checkpoint_dir, step, checkpoint_name="latest")
            if trainer.accelerator.is_main_process:
                reload_sampling_worker(rollout_config, checkpoint_path, policy_step=step)
                if eval_enabled:
                    start_eval_async(rollout_config, eval_config)
            trainer.accelerator.wait_for_everyone()

    if trainer.accelerator.is_main_process and swanlab_run is not None:
        swanlab_run.finish()


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.data.math_datasets import load_local_dataset, load_math_dataset
from src.rewards.math_rewards import math_reward


def run_trl_sft(config: dict) -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    dataset_config = config["dataset"]
    if dataset_config.get("path"):
        dataset = load_local_dataset(
            dataset_config["path"],
            split=dataset_config.get("split", "train"),
            subset=dataset_config.get("subset"),
        )
    else:
        dataset = load_dataset(
            dataset_config["name"],
            dataset_config.get("subset"),
            split=dataset_config.get("split", "train"),
        )
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["name_or_path"])
    args = SFTConfig(
        output_dir=config["output_dir"],
        per_device_train_batch_size=config["training"].get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=config["training"].get("gradient_accumulation_steps", 1),
        gradient_checkpointing=config["training"].get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=float(config["training"].get("learning_rate", 2e-5)),
        num_train_epochs=float(config["training"].get("num_train_epochs", 1)),
        logging_steps=config["training"].get("logging_steps", 10),
    )
    trainer = SFTTrainer(
        model=config["model"]["name_or_path"],
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(config["output_dir"])


def _reward_func(prompts: list[str], completions: list[str], answer: list[str], **_) -> list[float]:
    return [
        math_reward(completion, gold).reward
        for completion, gold in zip(completions, answer, strict=True)
    ]


def run_trl_grpo(config: dict) -> None:
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(config["model"]["name_or_path"])
    examples = load_math_dataset(
        config["dataset"]["name"],
        split=config["dataset"].get("split", "train"),
        limit=config["dataset"].get("limit"),
        tokenizer=tokenizer,
        path=config["dataset"].get("path"),
        subset=config["dataset"].get("subset"),
    )
    dataset = Dataset.from_list(
        [{"prompt": ex.prompt, "answer": ex.answer, "dataset": ex.dataset} for ex in examples]
    )
    args = GRPOConfig(
        output_dir=config["output_dir"],
        num_generations=config["training"].get("group_size", 4),
        beta=float(config["training"].get("kl_beta", 0.04)),
        epsilon=float(config["training"].get("clip_epsilon", 0.2)),
        max_completion_length=config["generation"].get("max_new_tokens", 512),
        per_device_train_batch_size=config["training"].get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=config["training"].get("gradient_accumulation_steps", 1),
        gradient_checkpointing=config["training"].get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=float(config["training"].get("learning_rate", 1e-6)),
        logging_steps=config["training"].get("logging_steps", 10),
        use_vllm=config.get("vllm", {}).get("enabled", False),
        vllm_mode=config.get("vllm", {}).get("mode", "server"),
    )
    trainer = GRPOTrainer(
        model=config["model"]["name_or_path"],
        reward_funcs=_reward_func,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(config["output_dir"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["sft", "grpo"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.mode == "sft":
        run_trl_sft(config)
    else:
        run_trl_grpo(config)


if __name__ == "__main__":
    main()

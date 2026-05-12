from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are a helpful assistant.  Solve the math problem. You first think about the "
    "reasoning process in your mind and then provide the user with the answer. "
    "Put reasoning inside <think> </think> and the final answer inside <answer> </answer>."
)


@dataclass(frozen=True)
class MathExample:
    dataset: str
    prompt: str
    answer: str
    question: str
    metadata: dict


def build_prompt(question: str, tokenizer: Any | None = None) -> str:
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _gsm8k_answer(raw_answer: str) -> str:
    return raw_answer.split("####")[-1].strip()


def _dataset_loader_from_suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return "parquet"
    if suffix in {".json", ".jsonl"}:
        return "json"
    if suffix == ".csv":
        return "csv"
    raise ValueError(f"Unsupported local dataset file type: {path}")


def _local_split_files(path: Path, split: str, subset: str | None) -> list[Path]:
    if path.is_file():
        return [path]

    search_dirs = []
    if subset:
        search_dirs.append(path / subset)
    search_dirs.append(path)
    patterns = [
        f"{split}-*.parquet",
        f"{split}.parquet",
        f"{split}-*.jsonl",
        f"{split}.jsonl",
        f"{split}-*.json",
        f"{split}.json",
        f"{split}-*.csv",
        f"{split}.csv",
    ]
    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for pattern in patterns:
            files = sorted(search_dir.glob(pattern))
            if files:
                return files
    raise FileNotFoundError(f"No local dataset files found for split '{split}' under {path}")


def load_local_dataset(path: str | Path, split: str, subset: str | None = None):
    from datasets import load_dataset

    files = _local_split_files(Path(path), split, subset)
    loader = _dataset_loader_from_suffix(files[0])
    data_files = {split: [file.as_posix() for file in files]}
    return load_dataset(loader, data_files=data_files, split=split)


def load_math_dataset(
    name: str,
    split: str = "test",
    limit: int | None = None,
    tokenizer: Any | None = None,
    path: str | Path | None = None,
    subset: str | None = None,
) -> list[MathExample]:
    from datasets import load_dataset

    name = name.lower()
    if name in {"gsm8k", "openai/gsm8k"}:
        dataset = (
            load_local_dataset(path, split=split, subset=subset or "main")
            if path
            else load_dataset("openai/gsm8k", subset or "main", split=split)
        )
        rows = (
            MathExample(
                "gsm8k",
                build_prompt(row["question"], tokenizer),
                _gsm8k_answer(row["answer"]),
                row["question"],
                {"raw_answer": row["answer"]},
            )
            for row in dataset
        )
    elif name == "math500":
        dataset = load_dataset("HuggingFaceH4/MATH-500", split=split)
        rows = (
            MathExample(
                "math500",
                build_prompt(row["problem"], tokenizer),
                str(row["answer"]),
                row["problem"],
                {"subject": row.get("subject"), "level": row.get("level")},
            )
            for row in dataset
        )
    elif name == "svamp":
        dataset = load_dataset("ChilleD/SVAMP", split=split)
        rows = (
            MathExample(
                "svamp",
                build_prompt(f"{row['Body']} {row['Question']}", tokenizer),
                str(row["Answer"]),
                f"{row['Body']} {row['Question']}",
                {"equation": row.get("Equation")},
            )
            for row in dataset
        )
    else:
        raise ValueError(f"Unsupported dataset: {name}")
    examples = list(rows)
    return examples[:limit] if limit is not None else examples


def examples_from_jsonl(
    path: str | Path,
    dataset_name: str = "custom",
    tokenizer: Any | None = None,
) -> list[MathExample]:
    examples: list[MathExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            row: dict[str, Any] = json.loads(line)
            question = row["question"]
            examples.append(
                MathExample(
                    dataset_name,
                    row.get("prompt", build_prompt(question, tokenizer)),
                    str(row["answer"]),
                    question,
                    {
                        k: v
                        for k, v in row.items()
                        if k not in {"question", "prompt", "answer"}
                    },
                )
            )
    return examples

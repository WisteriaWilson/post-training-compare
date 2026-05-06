# LLM Post-Training Benchmark

A clean-room LLM post-training benchmark and training-system scaffold for comparing SFT, GRPO, GSPO, and CISPO on math reasoning tasks.

The project intentionally uses a hybrid design:

- Custom core trainer and losses for GRPO / GSPO / CISPO.
- TRL only as a baseline/reference layer, not as the main implementation.
- vLLM as an optional rollout/evaluation engine, not part of backpropagation.
- Accelerate + DeepSpeed for distributed training.
- Ray is out of scope for v1 and reserved for future multi-engine or multi-node work.

## Repository Layout

```text
src/
  algorithms/      # custom GRPO, GSPO, CISPO losses
  data/            # GSM8K, MATH500, SVAMP adapters
  inference/       # HF and vLLM generation engines
  rewards/         # format and math-answer rewards
  rollout/         # rollout schema and workers
configs/
  accelerate/      # Accelerate launch configs
  deepspeed/       # DeepSpeed ZeRO configs
  eval/            # eval configs
  train/           # train configs
scripts/           # command-line entrypoints
tests/             # unit and smoke tests
```

## Quick Start

Install core dependencies:

```bash
pip install -r requirements.txt
```

Run unit tests:

```bash
pytest -q
```

Run HF evaluation:

```bash
python scripts/eval_model.py --config configs/eval/qwen2_5_1_5b.yaml --engine hf
python scripts/eval_model.py --config configs/eval/qwen2_5_1_5b.yaml --engine vllm-server
```

Run custom RL training with Accelerate:

```bash
accelerate launch --config_file configs/accelerate/deepspeed_zero2.yaml scripts/train_rl.py --config configs/train/grpo_qwen.yaml
```

Run TRL baselines:

```bash
python scripts/train_trl.py sft --config configs/train/sft_qwen.yaml
python scripts/train_trl.py grpo --config configs/train/trl_grpo_qwen.yaml
```

## Current Status

This initial version provides the project skeleton, tested loss functions, reward parsing, dataset adapters, inference-engine interfaces, and runnable CLI scaffolds. It is designed to be extended with real large-model runs on a Linux CUDA host.

## Metrics

The intended benchmark report includes accuracy, format accuracy, average reward, KL, clip ratio, tokens/sec, GPU hours, and peak GPU memory.

## License

Apache-2.0. See `LICENSE` and `THIRD_PARTY_NOTICES.md`.



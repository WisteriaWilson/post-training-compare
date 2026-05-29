# Async LLM RL Post-Training System

[English](README.md) | [简体中文](README.zh-CN.md)

A minimal, inspectable LLM reinforcement-learning post-training system for math reasoning.
It implements async rollout generation, bounded-staleness policy synchronization, custom GRPO/GSPO/CISPO objectives, distributed training, and evaluation on GSM8K.

## Highlights

- **Async rollout worker**: separates generation from training and prefetches rollout batches.
- **Bounded-staleness policy sync**: periodically reloads the latest policy checkpoint while the trainer corrects updates with old-policy logprobs.
- **Custom RL objectives**: implements GRPO, GSPO, and CISPO losses directly in PyTorch.
- **Distributed training**: runs policy optimization with Accelerate + DeepSpeed ZeRO-2.
- **Evaluation pipeline**: tracks answer accuracy, format accuracy, reward, KL, clip ratio, and response length.

## Key Results

Experiments use `Qwen2.5-1.5B-Instruct` on GSM8K with 3 AutoDL vGPU-32G GPUs.

| Algorithm | LR | Step 150 Answer Acc | Peak Answer Acc | Format Acc | Avg Response Len |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRPO | 5e-7 | 0.6250 | 0.6625 | 0.9813 | 169.1 |
| GSPO | 5e-7 | 0.6375 | 0.6938 | 0.9938 | 208.9 |
| CISPO | 5e-7 | 0.7000 | 0.7188 | 0.9875 | 218.0 |
| GRPO | 1e-6 | 0.6900 | 0.7100 | 0.9900 | 163.5 |
| GSPO | 1e-6 | 0.6600 | 0.7100 | 0.9800 | 222.8 |
| CISPO | 1e-6 | 0.7400 | 0.7600 | 0.9900 | 209.9 |

![GSM8K eval metrics at lr=5e-7](plots/eval_metrics_lr5e-7.png)

See the detailed report for training diagnostics, KL behavior, response-length analysis, and eval-sample-count notes: [reports/gsm8k_results.md](reports/gsm8k_results.md).

## System Architecture

```mermaid
flowchart LR
    P["Input prompts"]

    subgraph I["Inference engine"]
        I1["Load policy"]
        I2["Generate responses"]
        I3["Compute rewards and logprobs"]
        I1 --> I2 --> I3
    end

    subgraph T["Training engine"]
        T1["Build rollout batch"]
        T2["Compute RL loss"]
        T3["Update policy"]
        T1 --> T2 --> T3
    end

    P --> I1
    I3 -- "rollout samples" --> T1
    T3 -- "updated policy" --> I1
```

The system separates training from inference. Prompts enter the inference engine, which samples responses and returns rollout samples with rewards plus old/reference logprobs. The training engine consumes those samples, runs distributed policy optimization with Accelerate + DeepSpeed, updates the policy, and syncs the latest policy back to the inference engine.

The implementation uses asynchronous, bounded-staleness rollouts: the inference worker samples with the most recently synced policy checkpoint, which is refreshed every configured policy-sync interval, while the trainer corrects updates using old-policy logprobs.

## What This Project Demonstrates

- Building a small but complete LLM RL training loop instead of only implementing a loss function.
- Decoupling rollout generation from policy optimization through an HTTP sampling worker.
- Handling stale rollout samples with policy-step tracking and old-policy logprobs.
- Comparing token-level and sequence-level policy objectives under the same training framework.
- Producing reproducible plots and reports from logged training and evaluation metrics.

## Algorithms

For each prompt, the sampler draws a group of completions. Rewards are normalized within each group by default:

```math
A_{i,t}=A_i = \frac{r_i - mean(r^G_{i=1})} { std(r^G_{i=1})}
```

The reference KL uses the implementation approximation:

```math
\mathrm{KL}(\pi_{ref} \| \pi_{\theta}) ~= \frac{\pi_{ref}}{\pi_{\theta}} - \log \frac{\pi_{ref}}{\pi_{\theta}} - 1
```

**GRPO** applies PPO-style clipping at token level. It is a simple and stable group-relative baseline, but the token-level ratio can react strongly to local token probability changes even though the reward is assigned to the whole completion. In the current runs, GRPO tends to produce shorter responses than GSPO and CISPO.

```math
\begin{aligned}
\rho_{i,t} &=\frac{\pi_\theta(o_{i,t}\mid q,o_{i\lt t})}{\pi_{old}(o_{i,t}\mid q,o_{i\lt t})} \\
J(\theta) &=\frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left[\min\left(\rho_{i,t} A_{i,t},
\mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_{i,t}\right)-\beta \mathrm{KL}(\pi_{ref} \| \pi_{\theta})\right]
\end{aligned}
```

**GSPO** moves the ratio to sequence level to better align the policy update with sequence-level rewards. Its KL term is also sequence-averaged in this implementation, instead of being applied as an independent token-level objective term. This length-normalized sequence ratio and sequence KL reduce sensitivity to individual token spikes and avoid scaling the objective directly with response length. In the current runs, GSPO tends to preserve longer reasoning than GRPO.

```math
\begin{aligned}
s_i(\theta) &=\left[\frac{\pi_\theta(o_i\mid q)}{\pi_{old}(o_i\mid q)}\right]^{\frac{1}{|o_i|}} \\
J(\theta) &=\frac{1}{G} \sum_{i=1}^G\left[
\min\left(
s_i(\theta) A_{i,t},
\mathrm{clip}(s_i(\theta), 1-\epsilon, 1+\epsilon) A_{i,t}
\right)
- \beta \mathrm{KL}(\pi_{ref} \| \pi_{\theta})
\right]
\end{aligned}
```

**CISPO** uses an upper-capped token ratio in the policy objective. It targets the over-clipping problem where two-sided PPO-style clipping can suppress useful positive learning signal, while still capping overly large token updates. In the current runs, CISPO also favors longer responses and gives the strongest evaluation accuracy in this setting.

```math
\begin{aligned}
J(\theta) &=
\frac{1}{\sum_{i=1}^G |o_i|}
\sum_{i=1}^G \sum_{t=1}^{|o_i|}
\left[
\mathrm{sg}\left[
\mathrm{clip}(\rho_{i,t}, 1+\epsilon)
\right]
A_{i,t}\log \pi_\theta(o_{i,t}\mid q,o_{i\lt t})
- \beta \mathrm{KL}(\pi_{ref} \| \pi_{\theta})
\right]
\end{aligned}
```

## Dataset And Reward

The current experiments use local **GSM8K** data from `datasets/gsm8k`. Prompts ask the model to place reasoning in `<think>...</think>` and the final answer in `<answer>...</answer>`.

Reward is computed by `src/rewards/math_rewards.py`:

- Format reward: `+1.25` if both required tags exist, otherwise `-1.0`.
- Answer reward: `+1.0` if the final number inside `<answer>` matches the gold answer, otherwise `-1.0`.
- Total reward: `format_reward + answer_reward`.

## Experiment Details

### Experiment Setup

| Item | Setting |
| --- | --- |
| Hardware | 3 x AutoDL vGPU-32G |
| model | qwen2.5-1.5B-Instruct |
| Sampling GPU | GPU0 |
| Training GPUs | GPU1 / GPU2 |
| Training backend | Accelerate + DeepSpeed ZeRO-2 |
| Training steps | 150 steps |
| Wall-clock time | About 40 minutes |

The plotted curves are evaluation metrics, not per-batch training metrics. Evaluation is run after policy sync, every 10 training steps in these runs.

Main findings from the current GSM8K runs:

- **CISPO is strongest in the current setting**: at lr=5e-7, CISPO reaches 0.70 answer accuracy at step 150, ahead of GSPO 0.6375 and GRPO 0.625.
- **All three methods quickly learn output format**: format accuracy rises from about 0.775 to roughly 0.98-1.00.
- **Response length differs by algorithm**: CISPO and GSPO produce longer responses, while GRPO trends shorter.
- **lr=1e-6 improves peak accuracy but is less smooth**: CISPO reaches 0.76 peak answer accuracy in the plotted window.

See detailed report: [reports/gsm8k_results.md](reports/gsm8k_results.md)

## Quick Start
We recommend using uv for dependency management.
Create a virtual environment with Python 3.10:

```bash
uv venv grpo --python 3.10
source grpo/bin/activate
```

Install dependencies:

```bash
uv pip install -r requirements.txt
```

Download the GSM8K and Qwen2.5-1.5B-Instruct model:

```bash
git clone https://huggingface.co/datasets/openai/gsm8k
git clone https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct models/Qwen2.5-1.5B-Instruct
```

The provided training configs enable SwanLab tracking by default. Run SwanLab login before training, or set `tracking.swanlab.enabled: false` in the config:

```bash
swanlab login
```

Optional cleanup:

```bash
#clear the output
rm -rf ./output
```

Start the sampling worker on 1 GPU:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/sampling_worker.py --config configs/train/grpo_qwen.yaml
```

Run custom RL training on 2 GPU:

```bash
CUDA_VISIBLE_DEVICES=1,2 accelerate launch --config_file configs/accelerate/deepspeed_zero2.yaml scripts/train_rl.py --config configs/train/grpo_qwen.yaml
```

Switch algorithms by using:

```bash
configs/train/grpo_qwen.yaml
configs/train/gspo_qwen.yaml
configs/train/cispo_qwen.yaml
```



## Repository Layout

```text
src/
  algorithms/      GRPO, GSPO, CISPO losses
  data/            GSM8K / math dataset adapters and prompt formatting
  inference/       HF and vLLM generation interfaces
  rewards/         math answer and format reward
  rollout/         rollout sample schema and logprob helpers
scripts/
  sampling_worker.py   HTTP rollout, async prefetch, policy reload, eval
  train_rl.py          custom RL trainer 
plots/
  *.png                summary figures
configs/
  train/               algorithm configs
  accelerate/          distributed launch configs
  deepspeed/           ZeRO configs
```

## References And Acknowledgements

This project is built on ideas and resources from the open LLM community. Thanks to:

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) for GRPO.
- [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) for GSPO.
- [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585) for CISPO.
- [MiniMind](https://github.com/jingyaogong/minimind) for its clear, educational LLM training pipeline.
- [TeenLucifer/grpo_reproduce](https://github.com/TeenLucifer/grpo_reproduce/tree/master) for the GRPO/GSPO reproduction reference.
- [Qwen2.5](https://arxiv.org/abs/2412.15115) for high-quality Qwen-series pretrained models.
- [GSM8K](https://arxiv.org/abs/2110.14168) for high-quality math QA data.

## License

Apache-2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

# Async LLM RL Post-Training System

[English](README.md) | [简体中文](README.zh-CN.md)

面向数学推理的最小、可检查 LLM RL post-training 训练系统。
本 repo 实现了 async rollout generation、bounded-staleness policy synchronization、自定义 GRPO/GSPO/CISPO objectives、distributed training，以及 GSM8K evaluation。

## Highlights

- **Async rollout worker**：将 generation 与 training 分离，并支持 rollout batch 预取。
- **Bounded-staleness policy sync**：定期 reload 最新 policy checkpoint，同时 trainer 使用 old-policy logprobs 修正更新。
- **Custom RL objectives**：直接用 PyTorch 实现 GRPO、GSPO 和 CISPO loss。
- **Distributed training**：使用 Accelerate + DeepSpeed ZeRO-2 执行 policy optimization。
- **Evaluation pipeline**：跟踪 answer accuracy、format accuracy、reward、KL、clip ratio 和 response length。

## Key Results

实验使用 `Qwen2.5-1.5B-Instruct`，在 3 张 AutoDL vGPU-32G 上训练，并在 GSM8K 上评估。

| Algorithm | LR | Step 150 Answer Acc | Peak Answer Acc | Format Acc | Avg Response Len |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRPO | 5e-7 | 0.6250 | 0.6625 | 0.9813 | 169.1 |
| GSPO | 5e-7 | 0.6375 | 0.6938 | 0.9938 | 208.9 |
| CISPO | 5e-7 | 0.7000 | 0.7188 | 0.9875 | 218.0 |
| GRPO | 1e-6 | 0.6900 | 0.7100 | 0.9900 | 163.5 |
| GSPO | 1e-6 | 0.6600 | 0.7100 | 0.9800 | 222.8 |
| CISPO | 1e-6 | 0.7400 | 0.7600 | 0.9900 | 209.9 |

![GSM8K eval metrics at lr=5e-7](plots/eval_metrics_lr5e-7.png)

详细训练诊断、KL 行为、response length 分析和 eval sample count 说明见：[reports/gsm8k_results.md](reports/gsm8k_results.md)。

## 系统架构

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

系统将 training 与 inference 分离。Prompts 进入 inference engine，由 inference engine 采样 responses，并返回包含 rewards、old/reference logprobs 的 rollout samples。Training engine 消费这些 samples，通过 Accelerate + DeepSpeed 执行 distributed policy optimization，更新 policy，并将最新 policy 同步回 inference engine。

当前实现使用 asynchronous、bounded-staleness rollouts：inference worker 使用最近一次同步的 policy checkpoint 采样，该 checkpoint 会按配置的 policy-sync interval 定期刷新；trainer 则通过 old-policy logprobs 修正更新。

## 这个项目展示什么

- 构建一个小而完整的 LLM RL training loop，而不只是实现单个 loss function。
- 通过 HTTP sampling worker 将 rollout generation 与 policy optimization 解耦。
- 使用 policy-step tracking 和 old-policy logprobs 处理 stale rollout samples。
- 在同一套训练框架下比较 token-level 与 sequence-level policy objectives。
- 从训练和评估日志生成可复现 plots 与 report。

## 算法

对于每个 prompt，sampler 会采样一组回答。默认情况下，rewards 在 group 内进行归一化：

```math
A_{i,t}=A_i = \frac{r_i - mean(r^G_{i=1})} { std(r^G_{i=1})}
```

Reference KL 使用的近似形式：

```math
\mathrm{KL}(\pi_{ref} \| \pi_{\theta}) ~= \frac{\pi_{ref}}{\pi_{\theta}} - \log \frac{\pi_{ref}}{\pi_{\theta}} - 1
```

**GRPO** 在 token level 应用 PPO-style clipping。它是一个简单且稳定的 group-relative baseline，但 token-level ratio 会对局部 token 概率变化较敏感，而 reward 实际上分配给整个 completion。在当前实验中，GRPO 生成的 responses 通常比 GSPO 和 CISPO 更短。

```math
\begin{aligned}
\rho_{i,t} &=
\frac{\pi_\theta(o_{i,t}\mid q,o_{i\lt t})}
{\pi_{old}(o_{i,t}\mid q,o_{i\lt t})} \\
J(\theta) &=
\frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|}
\sum_{t=1}^{|o_i|}
\left[
\min\left(
\rho_{i,t} A_{i,t},
\mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_{i,t}
\right)
- \beta \mathrm{KL}(\pi_{ref} \| \pi_{\theta})
\right]
\end{aligned}
```

**GSPO** 将 ratio 移到 sequence level，以便让 policy update 更贴近 sequence-level rewards。在当前实现中，它的 KL 项也采用 sequence-averaged KL，而不是作为独立的 token-level objective term 应用。Length-normalized sequence ratio 与 sequence KL 能降低单个 token spike 的影响，并避免 objective 直接随 response length 放大。在当前实验中，GSPO 相比 GRPO 更倾向于保留较长 reasoning。

```math
\begin{aligned}
s_i(\theta) &=
\left[
\frac{\pi_\theta(o_i\mid q)}
{\pi_{old}(o_i\mid q)}
\right]^{\frac{1}{|o_i|}} \\
J(\theta) &=
\frac{1}{G} \sum_{i=1}^G
\left[
\min\left(
s_i(\theta) A_{i,t},
\mathrm{clip}(s_i(\theta), 1-\epsilon, 1+\epsilon) A_{i,t}
\right)
- \beta \mathrm{KL}(\pi_{ref} \| \pi_{\theta})
\right]
\end{aligned}
```

**CISPO** 在 policy objective 中使用有上界的 token ratio。它针对 two-sided PPO-style clipping 可能过度压制有效正向学习信号的问题，同时仍然限制过大的更新。在当前实验中，CISPO 也偏向较长 responses，并在该 setting 下取得最强 evaluation accuracy。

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

## Dataset 与 Reward

当前实验使用 `datasets/gsm8k` 中的本地 **GSM8K** 数据。Prompts 要求 model 将 reasoning 放在 `<think>...</think>` 中，并将最终答案放在 `<answer>...</answer>` 中。

Reward 由 `src/rewards/math_rewards.py` 计算：

- Format reward：如果两个必需 tag 都存在，则为 `+1.25`，否则为 `-1.0`。
- Answer reward：如果 `<answer>` 中的最终数字与 gold answer 匹配，则为 `+1.0`，否则为 `-1.0`。
- Total reward：`format_reward + answer_reward`。

## 实验细节

### 实验设置

| Item | Setting |
| --- | --- |
| 硬件| 3 x AutoDL vGPU-32G |
| 模型| qwen2.5-1.5B-Instruct |
| 采样 GPU | GPU0 |
| 训练 GPUs | GPU1 / GPU2 |
| Training backend | Accelerate + DeepSpeed ZeRO-2 |
| 训练步数 | 150 steps |
| 时长 | About 40 minutes |

图中的曲线是评估的数据，不是每个 batch 的训练数据。在这些实验中，评估会在参数同步后运行，每 10 个 training steps 一次。

当前 GSM8K 实验的主要结论：

- **CISPO 在当前 setting 下最强**：在 lr=5e-7 时，CISPO 在 step 150 达到 0.70 answer accuracy，高于 GSPO 的 0.6375 和 GRPO 的 0.625。
- **三种方法都能快速学会 output format**：format accuracy 从约 0.775 提升到约 0.98-1.00。
- **不同算法的 response length 存在差异**：CISPO 和 GSPO 生成更长 responses，而 GRPO 更短。
- **lr=1e-6 提高 peak accuracy，但曲线更不平滑**：CISPO 在 plotted window 中达到 0.76 peak answer accuracy。

详细报告见：[reports/gsm8k_results.md](reports/gsm8k_results.md)

## Quick Start

推荐使用 uv 管理依赖。

创建 Python 3.10 virtual environment：

```bash
uv venv grpo --python 3.10
source grpo/bin/activate
```

安装依赖：

```bash
uv pip install -r requirements.txt
```

下载 GSM8K 和 Qwen2.5-1.5B-Instruct model：

```bash
git clone https://huggingface.co/datasets/openai/gsm8k
git clone https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct models/Qwen2.5-1.5B-Instruct
```

当前提供的 training configs 默认开启 SwanLab tracking。训练前需要先运行 SwanLab login，或者在 config 中设置 `tracking.swanlab.enabled: false`：

```bash
swanlab login
```

可选清理：

```bash
# clear the output
rm -rf ./output
```

在 1 张 GPU 上启动 sampling worker：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/sampling_worker.py --config configs/train/grpo_qwen.yaml
```

在 2 张 GPU 上运行 custom RL training：

```bash
CUDA_VISIBLE_DEVICES=1,2 accelerate launch --config_file configs/accelerate/deepspeed_zero2.yaml scripts/train_rl.py --config configs/train/grpo_qwen.yaml
```

通过切换 config 使用不同算法：

```bash
configs/train/grpo_qwen.yaml
configs/train/gspo_qwen.yaml
configs/train/cispo_qwen.yaml
```

## Repo 结构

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

## References 与致谢

本项目基于 open LLM community 的相关工作与资源。感谢：

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) 对 GRPO 的贡献。
- [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) 对 GSPO 的贡献。
- [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585) 对 CISPO 的贡献。
- [MiniMind](https://github.com/jingyaogong/minimind) 提供清晰、教学友好的 LLM training pipeline。
- [TeenLucifer/grpo_reproduce](https://github.com/TeenLucifer/grpo_reproduce/tree/master) 提供 GRPO/GSPO reproduction reference。
- [Qwen2.5](https://arxiv.org/abs/2412.15115) 提供高质量 Qwen-series pretrained models。
- [GSM8K](https://arxiv.org/abs/2110.14168) 提供高质量 math QA data。

## License

Apache-2.0。见 [LICENSE](LICENSE) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

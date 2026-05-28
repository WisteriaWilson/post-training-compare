# GSM8K RL Post-Training Results

This report summarizes the current custom RL post-training experiments for GRPO, GSPO, and CISPO on GSM8K. The runs compare two learning rates, `5e-7` and `1e-6`, using the same training framework and reward function.

## Experimental Setup

| Item | Setting |
| --- | --- |
| Base model | `models/Qwen2.5-1.5B-Instruct` |
| Reference model | `models/Qwen2.5-1.5B-Instruct` |
| Dataset | GSM8K local split from `datasets/gsm8k` |
| Training examples | 1024 train questions |
| Algorithms | GRPO, GSPO, CISPO |
| Group size | 4 completions per prompt |
| Reward normalization | Group normalization |
| Max generation length | 512 tokens |
| Sampling | temperature 0.7, top-p 0.95 |
| KL coefficient | `beta = 0.04` |
| Clip epsilon | `epsilon = 0.2` |
| Rollout | Async HF sampling worker |
| Policy sync interval | 10 training steps |
| Max rollout staleness | 14 steps |
| Logging | SwanLab exported CSVs |
| Plotted window | Steps 0-150 for eval, steps 1-150 for training diagnostics |

The training system separates inference and training. The inference worker samples responses, computes rewards, and records old-policy and reference-policy logprobs. The trainer consumes rollout samples, computes the selected RL loss, updates the policy, saves a latest checkpoint, and reloads the inference worker on the configured sync interval.

## Reward Rule

The prompt asks the model to put reasoning inside `<think>...</think>` and the final answer inside `<answer>...</answer>`.

Reward is computed as:

```text
reward = format_reward + answer_reward
```

Where:

- `format_reward = +1.25` if both required tags exist, otherwise `-1.0`.
- `answer_reward = +1.0` if the final number inside `<answer>` matches the gold answer, otherwise `-1.0`.

The maximum per-sample reward is therefore `2.25`.

## Evaluation Results

### Learning Rate 5e-7

![Evaluation metrics at lr=5e-7](../plots/eval_metrics_lr5e-7.png)

At `lr=5e-7`, all three methods improve quickly over the initial model. CISPO gives the strongest final result in the plotted window.

| Algorithm | Answer accuracy at step 150 | Peak answer accuracy | Reward mean at step 150 | Format accuracy at step 150 | Avg response len at step 150 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRPO | 0.6250 | 0.6625 | 1.4578 | 0.9813 | 169.1 |
| GSPO | 0.6375 | 0.6938 | 1.5109 | 0.9938 | 208.9 |
| CISPO | 0.7000 | 0.7188 | 1.6219 | 0.9875 | 218.0 |

### Learning Rate 1e-6

![Evaluation metrics at lr=1e-6](../plots/eval_metrics_lr1e-6.png)

At `lr=1e-6`, peak scores are higher, but the curves are noisier. CISPO again has the strongest peak and final accuracy.

| Algorithm | Answer accuracy at step 150 | Peak answer accuracy | Reward mean at step 150 | Format accuracy at step 150 | Avg response len at step 150 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRPO | 0.6900 | 0.7100 | 1.6075 | 0.9900 | 163.5 |
| GSPO | 0.6600 | 0.7100 | 1.5250 | 0.9800 | 222.8 |
| CISPO | 0.7400 | 0.7600 | 1.7075 | 0.9900 | 209.9 |

## Training Diagnostics

### Learning Rate 5e-7

![Training diagnostics at lr=5e-7](../plots/train_diagnostics_lr5e-7.png)

At `lr=5e-7`, training reward is noisy because each step uses a small rollout batch. CISPO reaches the maximum observed train reward by step 150, while eval accuracy improves more gradually. KL remains mostly low, with occasional spikes. GSPO reports zero clip ratio because its clipping is sequence-level and the sequence ratio rarely leaves the clipping range in these runs.

| Algorithm | Train reward at step 150 | Max train reward | KL at step 150 | Max KL | Clip ratio at step 150 | Max clip ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GRPO | 0.2188 | 2.2500 | 0.0199 | 0.0615 | 0.0069 | 0.0192 |
| GSPO | 1.2188 | 2.2500 | 0.0097 | 0.1217 | 0.0000 | 0.0000 |
| CISPO | 2.2500 | 2.2500 | 0.0389 | 0.0802 | 0.0048 | 0.0171 |

### Learning Rate 1e-6

![Training diagnostics at lr=1e-6](../plots/train_diagnostics_lr1e-6.png)

At `lr=1e-6`, training reward remains noisy but eval accuracy reaches higher peaks. KL spikes are larger than at `5e-7`, especially for GSPO. GRPO shows a higher token-level clip ratio than CISPO, indicating more frequent clipped token updates.

| Algorithm | Train reward at step 150 | Max train reward | KL at step 150 | Max KL | Clip ratio at step 150 | Max clip ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GRPO | 1.0000 | 2.2500 | 0.0075 | 0.1759 | 0.0154 | 0.0333 |
| GSPO | 1.7500 | 2.2500 | 0.0320 | 0.5185 | 0.0000 | 0.0000 |
| CISPO | 2.2500 | 2.2500 | 0.0275 | 0.2137 | 0.0057 | 0.0148 |

## KL Analysis

KL stays low for most steps, so the current `beta = 0.04` is not preventing learning. The main concern is spike behavior:

- `lr=5e-7`: KL spikes are moderate. GSPO reaches about `0.1217`, CISPO about `0.0802`, and GRPO about `0.0615`.
- `lr=1e-6`: KL spikes become much larger. GSPO reaches about `0.5185`, CISPO about `0.2137`, and GRPO about `0.1759`.

This suggests that `1e-6` can improve accuracy but should be monitored with tighter KL diagnostics, larger eval frequency, or a scheduler.

## Clip Ratio Analysis

GRPO has the highest clipping activity because it clips token-level ratios. CISPO clips only the upper side of token ratios and stays lower. GSPO reports zero clip ratio in these plots because its implementation clips the sequence-level ratio, and the sequence ratio did not exceed the clipping bounds in the observed window.

This means clip ratio should not be compared directly across algorithms without considering each algorithm's clipping unit.

## Response Length Analysis

Response length separates the algorithms clearly:

- GRPO produces the shortest responses in both learning-rate settings.
- GSPO and CISPO produce longer responses.
- Longer responses correlate with higher answer accuracy for CISPO in these runs, but this is not proof that longer reasoning is the cause. The reward only checks format and final numeric correctness, so length is an indirect diagnostic.

The response length difference should be tracked because very long responses can increase rollout cost and may hide format or verbosity regressions.

## Evaluation Sample Count Note

The exported eval curves appear to use different sample counts across learning-rate groups:

- `lr=5e-7` metrics move in increments consistent with about 160 eval examples.
- `lr=1e-6` metrics move in increments consistent with 100 eval examples.

Because of this, direct cross-learning-rate comparisons should be treated as approximate. Within each learning-rate group, comparisons between algorithms are more reliable because the algorithms share the same eval granularity.

Future runs should log and plot `total_examples` beside each eval metric, and keep eval sample count fixed across all compared runs.

## Checkpoint Retention Limitation

The current async rollout sync path writes a `latest` policy checkpoint for the sampling worker. This is enough for policy synchronization, but it limits post-hoc analysis because intermediate policy checkpoints may be overwritten or sparsely retained depending on `save_steps` and sync settings.

For better reproducibility, future runs should retain checkpoint snapshots for key eval steps, at least the best checkpoint by answer accuracy and the final checkpoint.

## Main Findings

1. CISPO is the strongest method in the current GSM8K setting for both learning rates.
2. `lr=1e-6` reaches higher peak answer accuracy than `5e-7`, but shows larger KL spikes and noisier curves.
3. All methods learn the required response format quickly, reaching roughly 0.98-1.00 format accuracy.
4. GRPO responses are consistently shorter, while GSPO and CISPO produce longer completions.

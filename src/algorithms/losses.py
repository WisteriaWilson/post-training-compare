from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch

RewardNormalization = Literal["none", "group", "batch"]


@dataclass(frozen=True)
class LossOutput:
    loss: torch.Tensor
    approx_kl: torch.Tensor
    clip_ratio: torch.Tensor
    mean_ratio: torch.Tensor


def select_completion_region(
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    new_logprobs: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return generated-token logprobs and mask."""
    if old_logprobs.shape != ref_logprobs.shape or old_logprobs.shape != new_logprobs.shape:
        raise ValueError("old/ref/new logprobs must have identical shapes")
    if attention_mask.shape[1] != old_logprobs.shape[1] + 1:
        raise ValueError("attention_mask must be one token longer than logprobs")
    if prompt_lengths.shape[0] != old_logprobs.shape[0]:
        raise ValueError("prompt_lengths must have one value per batch item")

    token_positions = torch.arange(old_logprobs.shape[1], device=old_logprobs.device).unsqueeze(0)
    completion_mask = token_positions >= (prompt_lengths.to(old_logprobs.device).unsqueeze(1) - 1)
    completion_mask = completion_mask & attention_mask[:, 1:].bool()
    return old_logprobs, ref_logprobs, new_logprobs, completion_mask.to(old_logprobs.dtype)


def normalize_rewards(
    rewards: torch.Tensor,
    group_size: int,
    mode: RewardNormalization = "group",
    eps: float = 1e-8,
) -> torch.Tensor:
    if rewards.ndim != 1:
        rewards = rewards.view(-1)
    if mode == "none":
        return rewards
    if mode == "batch":
        return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)
    if mode != "group":
        raise ValueError(f"Unsupported reward normalization: {mode}")
    if rewards.numel() % group_size != 0:
        raise ValueError("reward count must be divisible by group_size")
    grouped = rewards.view(-1, group_size)
    normalized = (grouped - grouped.mean(dim=1, keepdim=True)) / (
        grouped.std(dim=1, unbiased=False, keepdim=True) + eps
    )
    return normalized.view(-1)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    #一个batch全部有效token的平均
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def kl_approx(ref_logprobs: torch.Tensor, new_logprobs: torch.Tensor) -> torch.Tensor:
    log_ratio = ref_logprobs - new_logprobs
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    new_logprobs: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.04,
) -> LossOutput:
    old_lp, ref_lp, new_lp, mask = select_completion_region(
        old_logprobs, ref_logprobs, new_logprobs, attention_mask, prompt_lengths
    )
    advantages = advantages.view(-1, 1).to(new_lp.dtype)
    ratio = torch.exp(new_lp - old_lp)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    policy_objective = torch.minimum(ratio * advantages, clipped_ratio * advantages)
    kl = kl_approx(ref_lp, new_lp)
    token_loss = -(policy_objective - kl_beta * kl)
    lengths = mask.sum(dim=1).clamp_min(1.0)
    loss = ((token_loss * mask).sum(dim=1) / lengths).mean()
    clipped = ((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon)).to(mask.dtype)
    clip_ratio = (clipped * mask).sum() / mask.sum().clamp_min(1.0)
    return LossOutput(
        loss,
        masked_mean(kl, mask).detach(),
        clip_ratio.detach(),
        masked_mean(ratio, mask).detach(),
    )


def gspo_loss(
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    new_logprobs: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.04,
) -> LossOutput:
    old_lp, ref_lp, new_lp, mask = select_completion_region(
        old_logprobs, ref_logprobs, new_logprobs, attention_mask, prompt_lengths
    )
    advantages = advantages.view(-1, 1).to(new_lp.dtype)
    lengths = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    sequence_log_ratio = ((new_lp - old_lp) * mask).sum(dim=1, keepdim=True) / lengths
    sequence_ratio = torch.exp(sequence_log_ratio)
    clipped_ratio = torch.clamp(sequence_ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    policy_objective = torch.minimum(sequence_ratio * advantages, clipped_ratio * advantages)
    sequence_kl = (kl_approx(ref_lp, new_lp) * mask).sum(dim=1, keepdim=True) / lengths
    loss = -(policy_objective - kl_beta * sequence_kl).mean()
    clip_ratio = (
        (sequence_ratio < 1.0 - clip_epsilon) | (sequence_ratio > 1.0 + clip_epsilon)
    ).to(new_lp.dtype).mean()
    return LossOutput(
        loss,
        sequence_kl.mean().detach(),
        clip_ratio.detach(),
        sequence_ratio.mean().detach(),
    )


def cispo_loss(
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    new_logprobs: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.04,
) -> LossOutput:
    old_lp, ref_lp, new_lp, mask = select_completion_region(
        old_logprobs, ref_logprobs, new_logprobs, attention_mask, prompt_lengths
    )
    advantages = advantages.view(-1, 1).to(new_lp.dtype)
    ratio = torch.exp(new_lp - old_lp)
    capped_ratio = torch.clamp(ratio, max=1.0 + clip_epsilon).detach()
    kl = kl_approx(ref_lp, new_lp)
    loss = masked_mean(-(capped_ratio * advantages * new_lp - kl_beta * kl), mask)
    clip_ratio = ((ratio > 1.0 + clip_epsilon).to(mask.dtype) * mask).sum()
    clip_ratio = clip_ratio / mask.sum().clamp_min(1.0)
    return LossOutput(
        loss,
        masked_mean(kl, mask).detach(),
        clip_ratio.detach(),
        masked_mean(ratio, mask).detach(),
    )




def abcgrpo_loss(
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    new_logprobs: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.04,
) -> LossOutput:
    old_lp, ref_lp, new_lp, mask = select_completion_region(
        old_logprobs, ref_logprobs, new_logprobs, attention_mask, prompt_lengths
    )
    advantages = advantages.view(-1, 1).to(new_lp.dtype)
    ratio = torch.exp(new_lp - old_lp)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    policy_objective =  clipped_ratio * advantages
    kl = kl_approx(ref_lp, new_lp)
    token_loss = -(policy_objective - kl_beta * kl)
    lengths = mask.sum(dim=1).clamp_min(1.0)
    loss = ((token_loss * mask).sum(dim=1) / lengths).mean()
    clipped = ((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon)).to(mask.dtype)
    clip_ratio = (clipped * mask).sum() / mask.sum().clamp_min(1.0)
    return LossOutput(
        loss,
        masked_mean(kl, mask).detach(),
        clip_ratio.detach(),
        masked_mean(ratio, mask).detach(),
    )

def abccispo_loss(
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    new_logprobs: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.04,
) -> LossOutput:
    old_lp, ref_lp, new_lp, mask = select_completion_region(
        old_logprobs, ref_logprobs, new_logprobs, attention_mask, prompt_lengths
    )
    advantages = advantages.view(-1, 1).to(new_lp.dtype)
    ratio = torch.exp(new_lp - old_lp)
    upper = 1.0 + clip_epsilon
    q4_mask = (advantages < 0) & (ratio.detach() > upper)
    capped_ratio = torch.clamp(ratio, max=1.0 + clip_epsilon).detach()
    capped_ratio = torch.where(q4_mask, torch.zeros_like(capped_ratio), capped_ratio)
    kl = kl_approx(ref_lp, new_lp)
    loss = masked_mean(-(capped_ratio * advantages * new_lp - kl_beta * kl), mask)
    clip_ratio = ((ratio > 1.0 + clip_epsilon).to(mask.dtype) * mask).sum()
    clip_ratio = clip_ratio / mask.sum().clamp_min(1.0)
    return LossOutput(
        loss,
        masked_mean(kl, mask).detach(),
        clip_ratio.detach(),
        masked_mean(ratio, mask).detach(),
    )






LOSS_REGISTRY: dict[str, Callable] = {
    "grpo": grpo_loss,
    "gspo": gspo_loss,
    "cispo": cispo_loss,
    "abcgrpo": abcgrpo_loss,
    "abccispo": abccispo_loss,
}


def get_loss_fn(name: str) -> Callable:
    try:
        return LOSS_REGISTRY[name]
    except KeyError as exc:
        supported = ", ".join(sorted(LOSS_REGISTRY))
        raise ValueError(f"Unsupported algorithm {name!r}. Supported: {supported}") from exc

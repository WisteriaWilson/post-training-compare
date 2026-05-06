import torch

from src.algorithms.losses import cispo_loss, grpo_loss, gspo_loss, normalize_rewards


def _batch():
    old = torch.log(torch.tensor([[0.4, 0.5, 0.6, 0.7], [0.5, 0.5, 0.5, 0.5]], dtype=torch.float32))
    ref = old.clone()
    new = old.clone().requires_grad_(True)
    attention = torch.ones(2, 5)
    prompt_lengths = torch.tensor([2, 2])
    advantages = torch.tensor([1.0, -1.0])
    return old, ref, new, attention, prompt_lengths, advantages


def test_grpo_loss_backward():
    old, ref, new, attention, prompt_lengths, advantages = _batch()
    output = grpo_loss(old, ref, new, attention, prompt_lengths, advantages)
    output.loss.backward()
    assert new.grad is not None
    assert torch.isfinite(output.loss)


def test_gspo_sequence_ratio_has_scalar_per_sequence_behavior():
    old, ref, new, attention, prompt_lengths, advantages = _batch()
    output = gspo_loss(old, ref, new, attention, prompt_lengths, advantages)
    assert torch.isfinite(output.loss)
    assert output.mean_ratio.ndim == 0


def test_cispo_clamped_ratio_detaches_ratio_path():
    old, ref, new, attention, prompt_lengths, advantages = _batch()
    output = cispo_loss(old, ref, new, attention, prompt_lengths, advantages, kl_beta=0.0)
    output.loss.backward()
    assert new.grad is not None
    assert torch.isfinite(new.grad).all()


def test_reward_normalization_group():
    rewards = torch.tensor([1.0, 3.0, 10.0, 14.0])
    normalized = normalize_rewards(rewards, group_size=2, mode="group")
    assert torch.allclose(normalized.view(2, 2).mean(dim=1), torch.zeros(2), atol=1e-6)

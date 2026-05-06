from src.rollout.rollout_worker import RolloutSample


def test_rollout_sample_schema_defaults():
    sample = RolloutSample(prompt="p", response="r")
    assert sample.prompt_ids == []
    assert sample.old_logprobs == []
    assert sample.reward == 0.0

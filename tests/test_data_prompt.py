from src.data.math_datasets import build_prompt


def test_build_prompt_contains_required_tags_instruction():
    prompt = build_prompt("What is 1+1?")
    assert "<think>" in prompt
    assert "<answer>" in prompt
    assert "What is 1+1?" in prompt

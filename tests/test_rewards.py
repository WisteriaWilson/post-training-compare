from src.rewards.math_rewards import extract_final_answer, math_reward, parse_number


def test_parse_number_variants():
    assert parse_number("1,234") == 1234.0
    assert parse_number("3/4") == 0.75
    assert parse_number("-2.5") == -2.5


def test_extract_final_answer():
    assert extract_final_answer("<think>x</think><answer>first 1 then 42</answer>") == "42"
    assert extract_final_answer("no answer") is None


def test_math_reward_correct_format_and_answer():
    result = math_reward("<think>2+2</think><answer>4</answer>", "4")
    assert result.format_reward == 1.25
    assert result.answer_reward == 1.0
    assert result.reward == 2.25


def test_math_reward_missing_answer_tag():
    result = math_reward("4", "4")
    assert result.format_reward == -1.0
    assert result.answer_reward == -1.0

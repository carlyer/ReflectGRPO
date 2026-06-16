"""Unit tests for Phase 2 reward functions.

Usage:
    cd /ssd1/liuhanye/workspace/GRPO
    /ssd3/liuhanye/envs/grpo/bin/python -m pytest tests/test_rewards.py -s
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch

from reward.rule_reward import (
    correctness_reward,
    grounding_reward,
    extract_choice_letter,
)
from reward.reflection_reward import reflection_reward, parse_reflection
from reward.consistency_reward import consistency_reward


def test_extract_choice_letter():
    assert extract_choice_letter("A") == "A"
    assert extract_choice_letter("  B  ") == "B"
    assert extract_choice_letter("The answer is C") == "C"
    assert extract_choice_letter("Answer: D") == "D"
    assert extract_choice_letter("") is None
    print("[extract_choice_letter] OK")


def test_correctness_reward():
    responses = ["A", "B", "C", "The answer is D"]
    examples = [
        {"answer": 0},
        {"answer": 1},
        {"correct_choice_idx": 2},
        {"correct_choice_idx": 3},
    ]
    rewards = correctness_reward(responses, examples)
    expected = torch.tensor([1.0, 1.0, 1.0, 1.0])
    assert torch.allclose(rewards, expected), rewards

    # Mixed answers
    responses2 = ["B", "A"]
    examples2 = [{"answer": 0}, {"answer": 0}]
    rewards2 = correctness_reward(responses2, examples2)
    expected2 = torch.tensor([0.0, 1.0])
    assert torch.allclose(rewards2, expected2), rewards2
    print("[correctness_reward] OK")


def test_grounding_reward():
    responses = [
        "A",  # too short
        "A because the image shows a dog",  # has keyword + length
        "B since we can see the sky",  # has keyword + length
        "C",  # no grounding
    ]
    rewards = grounding_reward(responses)
    assert rewards[0].item() == 0.0
    assert abs(rewards[1].item() - 0.2) < 1e-5
    assert abs(rewards[2].item() - 0.2) < 1e-5
    assert rewards[3].item() == 0.0
    print("[grounding_reward] OK")


def test_parse_reflection():
    text = "Answer: A\nReflection: I first thought B but the image shows A."
    ans, refl = parse_reflection(text)
    assert ans == "Answer: A"
    assert "first thought B" in refl

    text2 = "Just an answer"
    ans2, refl2 = parse_reflection(text2)
    assert refl2 is None  # single line, no reflection
    print("[parse_reflection] OK")


def test_reflection_reward():
    responses = [
        "Answer: A\nReflection: I made a mistake choosing B, corrected to A.",
        "Answer: A\nReflection: I am confident.",
        "Just answer A",
    ]
    rewards = reflection_reward(responses)
    assert abs(rewards[0].item() - 0.3) < 1e-5
    assert rewards[1].item() == 0.0
    assert rewards[2].item() == 0.0
    print("[reflection_reward] OK")


def test_consistency_reward():
    # Group 1: mostly A
    group1 = ["A", "A", "A", "B"]
    # Group 2: all C
    group2 = ["C", "C", "C"]
    rewards = consistency_reward([group1, group2])
    # 4 + 3 = 7 total
    assert rewards.shape == (7,)
    # Group1: A,A,A match majority -> 0.1; B does not -> 0.0
    for i in range(7):
        if i == 3:
            assert rewards[i].item() == 0.0
        else:
            assert abs(rewards[i].item() - 0.1) < 1e-5
    print("[consistency_reward] OK")


if __name__ == "__main__":
    test_extract_choice_letter()
    test_correctness_reward()
    test_grounding_reward()
    test_parse_reflection()
    test_reflection_reward()
    test_consistency_reward()
    print("\nAll Phase 2 reward tests passed.")

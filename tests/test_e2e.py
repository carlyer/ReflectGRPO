"""End-to-end smoke test for Phase 1.

Usage:
    cd /ssd1/liuhanye/workspace/GRPO
    /ssd3/liuhanye/envs/grpo/bin/python -m pytest tests/test_e2e.py -s
"""

import sys
import os

# Ensure project root is on path when running directly
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.scienceqa import load_scienceqa, format_scienceqa_prompt
from data.aokvqa import load_aokvqa, format_aokvqa_prompt
from model.vlm_policy import VLMPolicy
from rollout.generator import RolloutGenerator


def test_scienceqa_loader():
    ds = load_scienceqa("train")
    assert len(ds) > 0
    example = ds[0]
    assert "image" in example
    assert "question" in example
    assert "choices" in example
    print(f"[ScienceQA] Loaded {len(ds)} examples. First question: {example['question'][:60]}...")


def test_aokvqa_loader():
    ds = load_aokvqa("train")
    assert len(ds) > 0
    example = ds[0]
    assert "image" in example
    assert "question" in example
    print(f"[A-OKVQA] Loaded {len(ds)} examples. First question: {example['question'][:60]}...")


def test_prompt_formatting():
    ds = load_scienceqa("train")
    example = ds[0]
    messages = format_scienceqa_prompt(example)
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    print(f"[Prompt] Formatted message content length: {len(messages[0]['content'])} blocks")


def test_vlm_policy_generate():
    print("[VLM] Loading model (this may take a while)...")
    policy = VLMPolicy()
    ds = load_scienceqa("train")
    example = ds[0]
    messages = format_scienceqa_prompt(example)
    image = example["image"]

    print("[VLM] Generating single response...")
    responses = policy.generate(
        messages=[messages],
        images=[image],
        max_new_tokens=64,
        temperature=0.7,
        top_p=0.95,
    )
    assert len(responses) == 1
    print(f"[VLM] Response: {responses[0]}")


def test_rollout_generator():
    print("[Rollout] Loading model...")
    policy = VLMPolicy()
    generator = RolloutGenerator(policy)
    ds = load_scienceqa("train")
    example = ds[0]
    messages = format_scienceqa_prompt(example)
    image = example["image"]

    print("[Rollout] Generating group of 4 responses...")
    groups = generator.generate_group(
        messages=[messages],
        images=[image],
        group_size=4,
        max_new_tokens=64,
    )
    assert len(groups) == 1
    assert len(groups[0]) == 4
    for i, r in enumerate(groups[0]):
        print(f"  [{i}] {r}")


if __name__ == "__main__":
    test_scienceqa_loader()
    test_aokvqa_loader()
    test_prompt_formatting()
    test_vlm_policy_generate()
    test_rollout_generator()
    print("\nAll Phase 1 smoke tests passed.")

"""Smoke tests for Phase 3 trainers.

Usage:
    cd /ssd1/liuhanye/workspace/GRPO
    /ssd3/liuhanye/envs/grpo/bin/python -m pytest tests/test_trainers.py -s
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.scienceqa import load_scienceqa
from data.aokvqa import load_aokvqa
from trainer.reward_wrappers import make_combined_reward
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig


def test_dataset_format_for_trl():
    """Ensure datasets have the columns expected by TRL GRPOTrainer."""
    sq = load_scienceqa("train")
    assert "prompt" in sq.column_names
    assert "image" in sq.column_names
    assert "answer" in sq.column_names
    ex = sq[0]
    assert isinstance(ex["prompt"], list)
    assert ex["prompt"][0]["role"] == "user"
    print(f"[ScienceQA] prompt OK, columns: {sq.column_names}")

    ak = load_aokvqa("train")
    assert "prompt" in ak.column_names
    assert "image" in ak.column_names
    assert "correct_choice_idx" in ak.column_names
    print(f"[A-OKVQA] prompt OK, columns: {ak.column_names}")


def test_reward_wrapper():
    """Test TRL-compatible combined reward."""
    reward_fn = make_combined_reward()
    rewards = reward_fn(
        completions=[
            [{"role": "assistant", "content": "A"}],
            [{"role": "assistant", "content": "B"}],
        ],
        answer=[0, 0],
    )
    assert rewards[0] == 1.0
    assert rewards[1] == 0.0
    print("[reward_wrapper] OK")


def test_grpo_trainer_init():
    """Smoke-test GRPOTrainer can be instantiated with our dataset."""
    ds = load_scienceqa("train").select(range(4))
    reward_fn = make_combined_reward()

    args = GRPOConfig(
        output_dir="/tmp/grpo_smoke_test",
        num_generations=2,
        per_device_train_batch_size=2,
        generation_batch_size=2,
        max_completion_length=32,
        remove_unused_columns=False,
        logging_steps=1,
        num_train_epochs=1,
    )

    trainer = GRPOTrainer(
        model="/ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct",
        args=args,
        reward_funcs=reward_fn,
        train_dataset=ds,
        peft_config=LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]),
    )
    print("[GRPOTrainer init] OK")


if __name__ == "__main__":
    test_dataset_format_for_trl()
    test_reward_wrapper()
    test_grpo_trainer_init()
    print("\nAll Phase 3 trainer tests passed.")

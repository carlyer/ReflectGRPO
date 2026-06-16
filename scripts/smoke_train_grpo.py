"""Quick smoke test for GRPO training on a tiny subset.

Runs a single epoch on 32 examples with minimal generation length
to verify the full training loop works end-to-end.
"""

import sys
sys.path.insert(0, "/ssd1/liuhanye/workspace/GRPO")

import torch
from peft import LoraConfig

from data.scienceqa import load_scienceqa
from trainer.reward_wrappers import make_combined_reward
from trl import GRPOConfig, GRPOTrainer


def main():
    model_path = "/ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct"
    output_dir = "/ssd1/liuhanye/workspace/GRPO/outputs/grpo_smoke"

    # Tiny subset for fast iteration
    print("Loading dataset subset...")
    ds = load_scienceqa("train").select(range(32))

    reward_fn = make_combined_reward(weights={
        "correctness": 1.0,
        "grounding": 0.0,
        "reflection": 0.0,
    })

    args = GRPOConfig(
        output_dir=output_dir,
        num_generations=2,
        per_device_train_batch_size=2,
        generation_batch_size=2,
        max_completion_length=32,
        temperature=0.7,
        top_p=0.95,
        remove_unused_columns=False,
        logging_steps=1,
        num_train_epochs=1,
        learning_rate=1e-6,
        gradient_accumulation_steps=1,
        save_steps=10,
        bf16=False,
        fp16=True,
    )

    args.model_init_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )

    print("Initializing GRPOTrainer...")
    trainer = GRPOTrainer(
        model=model_path,
        args=args,
        reward_funcs=reward_fn,
        train_dataset=ds,
        peft_config=peft_config,
    )

    print("Starting smoke training (32 samples, 1 epoch)...")
    trainer.train()
    trainer.save_model(output_dir)
    print(f"Smoke test complete. Model saved to {output_dir}")


if __name__ == "__main__":
    main()

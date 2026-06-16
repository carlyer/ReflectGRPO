"""PPO baseline training script for VLM.

Uses the lightweight custom ``SimplePPOTrainer`` since TRL 1.5+ no longer
ships a stable PPOTrainer for VLM + rule-based rewards.

Usage:
    cd /ssd1/liuhanye/workspace/GRPO
    /ssd3/liuhanye/envs/grpo/bin/python train_ppo.py \
        --model_path /ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct \
        --output_dir ./outputs/ppo \
        --dataset_name scienceqa \
        --num_epochs 3 \
        --max_steps 200 \
        --batch_size 1 \
        --lr 1e-6 \
        --use_peft \
        --lora_r 16 \
        --lora_alpha 32
"""

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model

from data.scienceqa import load_scienceqa, format_scienceqa_prompt
from data.aokvqa import load_aokvqa, format_aokvqa_prompt
from model.vlm_policy import VLMPolicy
from trainer.callbacks import PPOMetricsLogger
from trainer.reward_wrappers import make_combined_reward
from trainer.ppo_trainer import SimplePPOTrainer


def collate_fn(batch: list[dict]) -> dict:
    """Collate a list of dataset examples into a batch dict."""
    return {
        "prompts": [ex["prompt"] for ex in batch],
        "images": [ex["image"] for ex in batch],
        "examples": [{k: v for k, v in ex.items() if k not in ("prompt", "image")} for ex in batch],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO baseline training for VLM")
    parser.add_argument("--model_path", default="/ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output_dir", default="./outputs/ppo")
    parser.add_argument("--dataset_name", default="scienceqa", choices=["scienceqa", "aokvqa"])
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=None, help="If set, overrides num_epochs")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--kl_coef", type=float, default=0.01)
    parser.add_argument("--max_completion_length", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--use_peft", action="store_true")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--reward_correctness", type=float, default=1.0)
    parser.add_argument("--reward_grounding", type=float, default=1.0)
    parser.add_argument("--reward_reflection", type=float, default=0.0)
    parser.add_argument("--use_reflection", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    # Dataset
    print(f"Loading dataset: {args.dataset_name}")
    if args.dataset_name == "scienceqa":
        dataset = load_scienceqa("train")
    else:
        dataset = load_aokvqa("train")

    if args.use_reflection:
        def _add_reflection_prompt(example):
            if args.dataset_name == "aokvqa":
                example["prompt"] = format_aokvqa_prompt(example, reflection=True)
            else:
                example["prompt"] = format_scienceqa_prompt(example, reflection=True)
            return example
        dataset = dataset.map(_add_reflection_prompt)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    # Models
    print("Loading policy model...")
    policy = VLMPolicy(model_path=args.model_path, device_map="auto")
    processor = policy.processor

    if args.use_peft:
        print("Applying LoRA...")
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj"],
        )
        policy.model = get_peft_model(policy.model, lora_config)
        policy.model.print_trainable_parameters()

    print("Loading reference model...")
    ref_policy = VLMPolicy(model_path=args.model_path, device_map="auto")
    if args.use_peft:
        ref_policy.model = get_peft_model(ref_policy.model, lora_config)
    ref_policy.model.eval()
    for param in ref_policy.model.parameters():
        param.requires_grad = False

    # Reward
    reward_fn = make_combined_reward(weights={
        "correctness": args.reward_correctness,
        "grounding": args.reward_grounding,
        "reflection": args.reward_reflection if args.use_reflection else 0.0,
    })

    # Trainer
    trainer = SimplePPOTrainer(
        policy=policy,
        ref_policy=ref_policy,
        processor=processor,
        reward_fn=reward_fn,
        lr=args.lr,
        clip_range=args.clip_range,
        kl_coef=args.kl_coef,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    # Metrics logger
    metrics_logger = PPOMetricsLogger(
        log_file=os.path.join(args.output_dir, "training_metrics.csv"),
        mode="csv",
    )

    # Train
    trainer.train(dataloader, num_epochs=args.num_epochs, max_steps=args.max_steps, logger=metrics_logger)

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    policy.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()

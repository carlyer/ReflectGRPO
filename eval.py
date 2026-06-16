"""Evaluation script for trained VLM policy.

Usage:
    cd /ssd1/liuhanye/workspace/GRPO
    /ssd3/liuhanye/envs/grpo/bin/python eval.py \
        --model_path ./outputs/grpo/checkpoint-500 \
        --dataset scienceqa \
        --split validation \
        --batch_size 4 \
        --output_file ./eval_results.json
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

from data.scienceqa import load_scienceqa, format_scienceqa_prompt
from data.aokvqa import load_aokvqa, format_aokvqa_prompt
from model.vlm_policy import VLMPolicy
from utils.metrics import evaluate_batch


def collate_fn(batch: list[dict]) -> dict:
    return {
        "prompts": [ex["prompt"] for ex in batch],
        "images": [ex["image"] for ex in batch],
        "examples": [{k: v for k, v in ex.items() if k not in ("prompt", "image")} for ex in batch],
    }


def evaluate(
    model_path: str,
    dataset_name: str,
    split: str,
    batch_size: int,
    max_new_tokens: int,
    output_file: str | None,
) -> dict:
    print(f"Loading model from {model_path} ...")
    policy = VLMPolicy(model_path=model_path, device_map="auto")

    print(f"Loading dataset: {dataset_name} / {split}")
    if dataset_name == "scienceqa":
        dataset = load_scienceqa(split)
    elif dataset_name == "aokvqa":
        dataset = load_aokvqa(split)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)

    all_responses = []
    all_examples = []

    for batch in dataloader:
        responses = policy.generate(
            messages=batch["prompts"],
            images=batch["images"],
            max_new_tokens=max_new_tokens,
            temperature=0.1,  # greedy-ish for eval
            top_p=1.0,
            do_sample=False,
        )
        all_responses.extend(responses)
        all_examples.extend(batch["examples"])

    metrics = evaluate_batch(all_responses, all_examples)
    metrics["num_samples"] = len(all_responses)

    print("Evaluation results:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    if output_file:
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {output_file}")

    # Also save raw responses for inspection
    if output_file:
        raw_file = output_file.replace(".json", "_raw.jsonl")
        with open(raw_file, "w", encoding="utf-8") as f:
            for resp, ex in zip(all_responses, all_examples):
                f.write(json.dumps({"response": resp, "example": ex}, ensure_ascii=False) + "\n")
        print(f"Raw responses saved to {raw_file}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate VLM policy")
    parser.add_argument("--model_path", required=True, help="Path to saved model/checkpoint")
    parser.add_argument("--dataset", default="scienceqa", choices=["scienceqa", "aokvqa"])
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--output_file", default="./eval_results.json")
    args = parser.parse_args()

    evaluate(
        model_path=args.model_path,
        dataset_name=args.dataset,
        split=args.split,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        output_file=args.output_file,
    )


if __name__ == "__main__":
    main()

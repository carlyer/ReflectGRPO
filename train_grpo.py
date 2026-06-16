"""GRPO training script for VLM (Qwen2.5-VL-7B-Instruct).

Usage:
    cd /ssd1/liuhanye/workspace/GRPO
    /ssd3/liuhanye/envs/grpo/bin/python train_grpo.py \
        --model_name_or_path /ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct \
        --output_dir ./outputs/grpo \
        --num_generations 8 \
        --temperature 0.7 \
        --top_p 0.95 \
        --max_completion_length 512 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 4 \
        --learning_rate 1e-6 \
        --num_train_epochs 3 \
        --save_steps 500 \
        --logging_steps 10 \
        --remove_unused_columns False \
        --use_peft \
        --lora_r 16 \
        --lora_alpha 32 \
        --use_reflection \
        --reward_grounding 1.0
"""

import os
import sys
import torch
from dataclasses import dataclass, field

from data.scienceqa import get_scienceqa_dataset_dict
from data.aokvqa import get_aokvqa_dataset_dict
from trainer.callbacks import MetricsLoggerCallback
from trainer.reward_wrappers import make_combined_reward

from trl import (
    GRPOConfig,
    GRPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_peft_config,
)


@dataclass
class RewardConfig:
    """Reward-function hyperparameters."""
    reward_correctness: float = field(default=1.0, metadata={"help": "Weight for correctness reward"})
    reward_grounding: float = field(default=1.0, metadata={"help": "Weight for grounding reward"})
    reward_reflection: float = field(default=0.0, metadata={"help": "Weight for reflection reward"})
    use_reflection: bool = field(default=False, metadata={"help": "Append reflection instruction to prompt"})


def main():
    parser = TrlParser((ScriptArguments, GRPOConfig, ModelConfig, RewardConfig))
    script_args, training_args, model_args, reward_args = parser.parse_args_and_config()

    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    training_args.model_init_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )

    # Ensure unused columns (answer, choices, etc.) are not dropped
    training_args.remove_unused_columns = False

    # Load dataset
    dataset_name = getattr(script_args, "dataset_name", "scienceqa")
    if dataset_name == "aokvqa":
        dataset_dict = get_aokvqa_dataset_dict()
    else:
        dataset_dict = get_scienceqa_dataset_dict()
    train_dataset = dataset_dict["train"]
    eval_dataset = dataset_dict.get("validation") if training_args.eval_strategy != "no" else None

    # Reflection flag controls both prompt formatting and reward weight
    use_reflection = reward_args.use_reflection
    if use_reflection:
        # Re-map prompts with reflection instruction
        def _add_reflection_prompt(example):
            from data.scienceqa import format_scienceqa_prompt
            from data.aokvqa import format_aokvqa_prompt
            if dataset_name == "aokvqa":
                example["prompt"] = format_aokvqa_prompt(example, reflection=True)
            else:
                example["prompt"] = format_scienceqa_prompt(example, reflection=True)
            return example
        train_dataset = train_dataset.map(_add_reflection_prompt)
        if eval_dataset is not None:
            eval_dataset = eval_dataset.map(_add_reflection_prompt)

    # Reward function
    reward_fn = make_combined_reward(weights={
        "correctness": reward_args.reward_correctness,
        "grounding": reward_args.reward_grounding,
        "reflection": reward_args.reward_reflection if use_reflection else 0.0,
    })

    # Metrics logger (separate from stdout to avoid tqdm corruption)
    metrics_cb = MetricsLoggerCallback(
        log_file=os.path.join(training_args.output_dir, "training_metrics.csv"),
        mode="csv",
    )

    # Train
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        reward_funcs=reward_fn,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=get_peft_config(model_args),
        callbacks=[metrics_cb],
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    main()

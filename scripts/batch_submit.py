"""Batch submission script for the 5 core experiments (A-E).

Sequentially runs experiments and redirects stdout/stderr to log files.
Usage:
    cd /ssd1/liuhanye/workspace/GRPO
    /ssd3/liuhanye/envs/grpo/bin/python scripts/batch_submit.py
"""

import os
import subprocess
import sys
from datetime import datetime


PROJECT_ROOT = "/ssd1/liuhanye/workspace/GRPO"
PYTHON = "/ssd3/liuhanye/envs/grpo/bin/python"
MODEL_PATH = "/ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct"
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

EXPERIMENTS = [
    {
        "name": "exp_a_grpo_base",
        "cmd": [
            PYTHON, "train_grpo.py",
            "--model_name_or_path", MODEL_PATH,
            "--output_dir", "./outputs/exp_a_grpo_base",
            "--dataset_name", "scienceqa",
            "--num_generations", "8",
            "--generation_batch_size", "8",
            "--max_completion_length", "512",
            "--per_device_train_batch_size", "1",
            "--gradient_accumulation_steps", "4",
            "--learning_rate", "1e-6",
            "--num_train_epochs", "3",
            "--save_steps", "500",
            "--logging_steps", "10",
            "--remove_unused_columns", "False",
            "--use_peft",
            "--lora_r", "16",
            "--lora_alpha", "32",
            "--lora_target_modules", "q_proj", "v_proj",
            "--bf16", "true",
            "--reward_correctness", "1.0",
            "--reward_grounding", "1.0",
            "--reward_reflection", "0.0",
        ],
    },
    {
        "name": "exp_b_ppo_base",
        "cmd": [
            PYTHON, "train_ppo.py",
            "--model_path", MODEL_PATH,
            "--output_dir", "./outputs/exp_b_ppo_base",
            "--dataset_name", "scienceqa",
            "--num_epochs", "3",
            "--batch_size", "1",
            "--lr", "1e-6",
            "--max_completion_length", "512",
            "--use_peft",
            "--lora_r", "16",
            "--lora_alpha", "32",
            "--reward_correctness", "1.0",
            "--reward_grounding", "1.0",
            "--reward_reflection", "0.0",
        ],
    },
    {
        "name": "exp_c_grpo_reflection",
        "cmd": [
            PYTHON, "train_grpo.py",
            "--model_name_or_path", MODEL_PATH,
            "--output_dir", "./outputs/exp_c_grpo_reflection",
            "--dataset_name", "scienceqa",
            "--num_generations", "8",
            "--generation_batch_size", "8",
            "--max_completion_length", "512",
            "--per_device_train_batch_size", "1",
            "--gradient_accumulation_steps", "4",
            "--learning_rate", "1e-6",
            "--num_train_epochs", "3",
            "--save_steps", "500",
            "--logging_steps", "10",
            "--remove_unused_columns", "False",
            "--use_peft",
            "--lora_r", "16",
            "--lora_alpha", "32",
            "--lora_target_modules", "q_proj", "v_proj",
            "--bf16", "true",
            "--use_reflection",
            "--reward_correctness", "1.0",
            "--reward_grounding", "1.0",
            "--reward_reflection", "0.3",
        ],
    },
    {
        "name": "exp_d_grpo_high_ground",
        "cmd": [
            PYTHON, "train_grpo.py",
            "--model_name_or_path", MODEL_PATH,
            "--output_dir", "./outputs/exp_d_grpo_high_ground",
            "--dataset_name", "scienceqa",
            "--num_generations", "8",
            "--generation_batch_size", "8",
            "--max_completion_length", "512",
            "--per_device_train_batch_size", "1",
            "--gradient_accumulation_steps", "4",
            "--learning_rate", "1e-6",
            "--num_train_epochs", "3",
            "--save_steps", "500",
            "--logging_steps", "10",
            "--remove_unused_columns", "False",
            "--use_peft",
            "--lora_r", "16",
            "--lora_alpha", "32",
            "--lora_target_modules", "q_proj", "v_proj",
            "--bf16", "true",
            "--reward_correctness", "1.0",
            "--reward_grounding", "2.0",
            "--reward_reflection", "0.0",
        ],
    },
    {
        "name": "exp_e_grpo_large_group",
        "cmd": [
            PYTHON, "train_grpo.py",
            "--model_name_or_path", MODEL_PATH,
            "--output_dir", "./outputs/exp_e_grpo_large_group",
            "--dataset_name", "scienceqa",
            "--num_generations", "16",
            "--generation_batch_size", "16",
            "--max_completion_length", "512",
            "--per_device_train_batch_size", "1",
            "--gradient_accumulation_steps", "4",
            "--learning_rate", "1e-6",
            "--num_train_epochs", "3",
            "--save_steps", "500",
            "--logging_steps", "10",
            "--remove_unused_columns", "False",
            "--use_peft",
            "--lora_r", "16",
            "--lora_alpha", "32",
            "--lora_target_modules", "q_proj", "v_proj",
            "--bf16", "true",
            "--reward_correctness", "1.0",
            "--reward_grounding", "1.0",
            "--reward_reflection", "0.0",
        ],
    },
]


def run_experiment(exp: dict) -> int:
    name = exp["name"]
    cmd = exp["cmd"]
    log_path = os.path.join(LOG_DIR, f"{name}.log")
    os.makedirs(LOG_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting {name}")
    print(f"Log: {log_path}")
    print(f"{'='*60}\n")

    with open(log_path, "w", encoding="utf-8") as log_f:
        log_f.write(f"# Experiment: {name}\n")
        log_f.write(f"# Started: {datetime.now().isoformat()}\n")
        log_f.write(f"# Command: {' '.join(cmd)}\n\n")
        log_f.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=PROJECT_ROOT,
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            log_f.write(line)
            log_f.flush()
        proc.wait()

    status = "SUCCESS" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {name} -> {status}\n")
    return proc.returncode


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    print(f"Batch submission started. Logs go to {LOG_DIR}")

    for exp in EXPERIMENTS:
        rc = run_experiment(exp)
        if rc != 0:
            print(f"WARNING: {exp['name']} exited with code {rc}. Continuing to next experiment...")

    print("\nAll experiments finished.")


if __name__ == "__main__":
    main()

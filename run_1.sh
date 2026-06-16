#!/bin/bash
cd /ssd1/liuhanye/workspace/GRPO

/ssd3/liuhanye/envs/grpo/bin/python train_grpo.py \
    --model_name_or_path /ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct \
    --output_dir ./outputs/grpo_mini \
    --dataset_name scienceqa \
    --num_generations 8 \
    --generation_batch_size 8 \
    --max_completion_length 512 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-6 \
    --num_train_epochs 1 \
    --max_steps 200 \
    --save_steps 100 \
    --logging_steps 10 \
    --disable_tqdm True \
    --remove_unused_columns False \
    --use_peft \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_target_modules q_proj v_proj \
    --bf16 true \
    --reward_correctness 1.0 \
    --reward_grounding 1.0 \
    --reward_reflection 0.0 \
    > logs/grpo_mini.log 2>&1

# ReflectGRPO: Reflection-Guided Reinforcement Learning for Vision-Language Models

This repository implements a lightweight research framework for improving
vision-language model reasoning with reinforcement learning. The project focuses
on Qwen2.5-VL and studies how PPO, GRPO, group sampling, and reflection-oriented
reward shaping affect multimodal reasoning, answer consistency, and
hallucination behavior.

The current codebase supports local dataset loading, VLM inference, rollout
generation, rule-based rewards, GRPO training with TRL, a compact PPO baseline,
metric logging, and smoke/unit tests.

## Motivation

Large vision-language models can answer multimodal questions, but they often
produce answers that are under-grounded in the image, inconsistent across
samples, or unable to revise an incorrect first guess. This project explores
whether reinforcement learning can encourage four behaviors:

- More accurate multiple-choice visual reasoning.
- Better use of image evidence in generated answers.
- More stable answers across grouped rollouts.
- Explicit self-checking through reflection-style responses.

## Method

The training pipeline is built around a policy VLM, a local multimodal dataset,
grouped response sampling, and a composite reward function.

```text
image + question
      |
      v
Qwen2.5-VL policy model
      |
      v
sample K candidate responses
      |
      v
rule rewards + reflection reward + optional consistency signal
      |
      v
GRPO / PPO policy update
```

### GRPO

GRPO is the main training method. For each prompt, the model samples a group of
candidate answers. Rewards are normalized within the group, so the update depends
on how a response performs relative to sibling responses for the same question:

```text
advantage_i = reward_i - mean(reward_group)
```

This avoids training a separate value model and is a good fit for small-batch VLM
experiments where memory is limited.

### PPO Baseline

The repository also includes a simple PPO-style baseline with KL regularization
against a frozen reference model:

```text
loss = policy_loss - beta * KL(policy || reference)
```

The PPO path is intentionally compact and is mainly used as a comparison point
for GRPO.

### Reward Design

The reward function combines several weak but interpretable signals:

- **Correctness reward**: gives credit when the extracted answer letter matches
  the ground-truth option.
- **Grounding reward**: gives a small bonus when the response contains visual
  evidence cues such as references to the image or visible objects.
- **Reflection reward**: gives a bonus when the model explicitly identifies a
  possible mistake and describes a correction.
- **Consistency reward**: estimates agreement within a group of sampled answers.

The default GRPO run uses correctness and grounding rewards. Reflection can be
enabled with `--use_reflection` and `--reward_reflection`.

## Repository Structure

```text
.
├── data/                 # ScienceQA and A-OKVQA dataset loaders
├── model/                # Qwen2.5-VL policy wrapper
├── reward/               # Correctness, grounding, reflection, consistency rewards
├── rollout/              # Batched rollout generation
├── trainer/              # PPO utilities, callbacks, reward wrappers
├── scripts/              # Monitoring, smoke runs, batch experiment submission
├── tests/                # Unit and smoke tests
├── train_grpo.py         # Main GRPO training entry point
├── train_ppo.py          # PPO baseline training entry point
└── eval.py               # Evaluation script
```

## Model

The experiments are designed around:

- **Qwen2.5-VL-7B-Instruct**
- LoRA fine-tuning with low-rank adapters
- Frozen or mostly frozen base model parameters for memory efficiency
- BF16/FP16 training depending on hardware support

The local development setup uses a local model path:

```text
/ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct
```

When running on another machine, replace this path with your own local model
directory or a Hugging Face model identifier.

## Datasets

The project currently targets two multimodal QA datasets.

### ScienceQA

ScienceQA is the primary dataset used for development and GRPO experiments. It
contains multimodal multiple-choice science questions with image, question,
answer choices, and ground-truth labels.

The local loader expects parquet files under:

```text
datasets/ScienceQA/data/
```

After filtering examples without images, the current local split sizes are:

| Split | Samples |
| --- | ---: |
| Train | 6,218 |
| Validation | 2,017 |

### A-OKVQA

A-OKVQA is included as a secondary benchmark for knowledge-intensive visual
question answering. The loader follows the same project-local dataset convention:

```text
datasets/A-OKVQA/
```

## Installation

Create an environment with PyTorch, Transformers, TRL, PEFT, Datasets, Pandas,
and PyTest installed. A typical setup is:

```bash
pip install torch transformers trl peft datasets pandas pyarrow pillow pytest
```

For Qwen2.5-VL, use a Transformers version that includes
`Qwen2_5_VLForConditionalGeneration`.

## Training

### GRPO

```bash
python train_grpo.py \
  --model_name_or_path /path/to/Qwen2.5-VL-7B-Instruct \
  --output_dir ./outputs/grpo \
  --dataset_name scienceqa \
  --num_generations 8 \
  --generation_batch_size 8 \
  --max_completion_length 512 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 1e-6 \
  --num_train_epochs 1 \
  --save_steps 100 \
  --logging_steps 10 \
  --remove_unused_columns False \
  --use_peft \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_target_modules q_proj v_proj \
  --bf16 true \
  --reward_correctness 1.0 \
  --reward_grounding 1.0 \
  --reward_reflection 0.0
```

### GRPO with Reflection

```bash
python train_grpo.py \
  --model_name_or_path /path/to/Qwen2.5-VL-7B-Instruct \
  --output_dir ./outputs/grpo_reflection \
  --dataset_name scienceqa \
  --num_generations 8 \
  --generation_batch_size 8 \
  --max_completion_length 512 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 1e-6 \
  --num_train_epochs 1 \
  --use_peft \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_target_modules q_proj v_proj \
  --bf16 true \
  --use_reflection \
  --reward_correctness 1.0 \
  --reward_grounding 1.0 \
  --reward_reflection 0.3
```

### PPO Baseline

```bash
python train_ppo.py \
  --model_path /path/to/Qwen2.5-VL-7B-Instruct \
  --output_dir ./outputs/ppo \
  --dataset_name scienceqa \
  --num_epochs 1 \
  --batch_size 1 \
  --lr 1e-6 \
  --use_peft \
  --lora_r 16 \
  --lora_alpha 32
```

## Evaluation

```bash
python eval.py \
  --model_path ./outputs/grpo \
  --dataset scienceqa \
  --split validation \
  --batch_size 4 \
  --max_new_tokens 512 \
  --output_file ./eval_results.json
```

The evaluator reports answer accuracy and auxiliary metrics implemented in
`utils/metrics.py`.

## Preliminary Results

The repository currently contains a small GRPO mini-run used to verify the
training path rather than to claim final benchmark performance. The run used
ScienceQA, Qwen2.5-VL-7B-Instruct, LoRA adapters, 8 generations per prompt, and
200 optimization steps.

| Run | Dataset | Steps | Reward Mean Range | Final Train Loss | Runtime |
| --- | --- | ---: | ---: | ---: | ---: |
| GRPO mini | ScienceQA | 200 | 0.55-1.00 | 5.62e-05 | 55.5 min |

The run confirms that dataset loading, model loading, grouped generation,
reward computation, LoRA training, checkpoint saving, and metric logging work
end to end. A full comparison should be run before reporting final accuracy.

The expected trend for the complete experiment suite is modest but useful:

| Method | Expected Effect |
| --- | --- |
| SFT / base VLM | Strong baseline, but inconsistent on some image-grounded questions |
| PPO | Small improvement from reward optimization, sensitive to KL and batch size |
| GRPO | More stable than PPO under grouped sampling and no separate value model |
| GRPO + Reflection | Best fit for questions requiring self-checking or answer revision |

## Planned Experiments

The intended experiment matrix is:

| Experiment | Method | Reward Setup | Purpose |
| --- | --- | --- | --- |
| A | GRPO | correctness + grounding | Main GRPO baseline |
| B | PPO | correctness + grounding | RL baseline |
| C | GRPO + reflection | correctness + grounding + reflection | Test self-correction |
| D | GRPO high grounding | stronger grounding weight | Test image-evidence reward |
| E | GRPO large group | larger generation group | Test group-size stability |

Main metrics:

- ScienceQA accuracy.
- A-OKVQA accuracy.
- Reward mean and reward standard deviation.
- Group answer consistency.
- Qualitative hallucination analysis.

## Tests

Run the reward unit tests:

```bash
python -m pytest tests/test_rewards.py -q
```

Expected output:

```text
6 passed
```

## Notes

Large local artifacts are intentionally excluded from version control:

- Dataset files under `datasets/`.
- Training outputs and checkpoints under `outputs/`.
- Runtime logs under `logs/`.
- Local environment/tool configuration files.

This keeps the repository focused on code, experiment configuration, and
reproducible training logic.

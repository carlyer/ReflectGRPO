"""Training configuration dataclasses."""

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ModelConfig:
    """Model and LoRA configuration."""

    model_path: str = "/ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct"
    torch_dtype: str = "float16"
    device_map: str | None = "auto"

    # LoRA
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # System
    freeze_vision: bool = True
    gradient_checkpointing: bool = True


@dataclass
class GRPOConfig:
    """GRPO training hyper-parameters."""

    output_dir: str = "./outputs/grpo"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1  # effective batch = batch * group_size
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-6
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_steps: int = 500

    # GRPO specific
    group_size: int = 8
    temperature: float = 0.7
    top_p: float = 0.95
    max_completion_length: int = 512
    clip_range: float = 0.2
    kl_coef: float = 0.01  # optional KL penalty in GRPO

    # Reward weights
    reward_weights: dict[str, float] = field(
        default_factory=lambda: {
            "correctness": 1.0,
            "grounding": 1.0,
            "reflection": 1.0,
            "consistency": 1.0,
        }
    )


@dataclass
class PPOConfig:
    """PPO baseline training hyper-parameters."""

    output_dir: str = "./outputs/ppo"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-6
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_steps: int = 500

    # PPO specific
    temperature: float = 0.7
    top_p: float = 0.95
    max_completion_length: int = 512
    clip_range: float = 0.2
    kl_coef: float = 0.01
    value_loss_coef: float = 0.5
    gae_lambda: float = 0.95
    gamma: float = 1.0

    # Reward
    reward_weights: dict[str, float] = field(
        default_factory=lambda: {
            "correctness": 1.0,
            "grounding": 1.0,
            "reflection": 1.0,
        }
    )

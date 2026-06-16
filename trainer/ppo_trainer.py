"""Lightweight custom PPO trainer for VLM baseline.

Since TRL 1.5+ moved PPO to ``trl.experimental`` and requires neural reward/value
models, we provide a small custom loop that works with our rule-based rewards.
"""

from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from model.vlm_policy import VLMPolicy
from rollout.generator import RolloutGenerator
from trainer.base import compute_log_probs, masked_mean


class SimplePPOTrainer:
    """Simplified PPO trainer using rule-based rewards (no separate value model).

    Advantages are estimated as ``reward - mean(reward)`` within a mini-batch
    (a simple baseline). For a full GAE value model, extend this class.
    """

    def __init__(
        self,
        policy: VLMPolicy,
        ref_policy: VLMPolicy,
        processor: AutoProcessor,
        reward_fn: Callable,
        lr: float = 1e-6,
        clip_range: float = 0.2,
        kl_coef: float = 0.01,
        max_completion_length: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ):
        self.policy = policy
        self.ref_policy = ref_policy
        self.processor = processor
        self.reward_fn = reward_fn
        self.generator = RolloutGenerator(policy)

        self.lr = lr
        self.clip_range = clip_range
        self.kl_coef = kl_coef
        self.max_completion_length = max_completion_length
        self.temperature = temperature
        self.top_p = top_p

        self.optimizer = torch.optim.AdamW(
            [p for p in policy.model.parameters() if p.requires_grad],
            lr=lr,
        )

    def _tokenize_prompts(
        self,
        prompts: list[list[dict]],
        images: list[Any],
    ) -> dict[str, torch.Tensor]:
        """Batch-tokenize prompts with images."""
        texts = [
            self.processor.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
        )
        return {k: v.to(self.policy.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    @torch.no_grad()
    def _generate_completions(
        self,
        prompt_inputs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate completions and return (full_ids, completion_mask)."""
        outputs = self.policy.model.generate(
            **prompt_inputs,
            max_new_tokens=self.max_completion_length,
            temperature=self.temperature,
            top_p=self.top_p,
            do_sample=True,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            eos_token_id=self.processor.tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=False,
        )
        full_ids = outputs.sequences  # (batch, prompt_len + comp_len)
        prompt_len = prompt_inputs["input_ids"].shape[1]
        comp_mask = torch.zeros_like(full_ids, dtype=torch.bool)
        comp_mask[:, prompt_len:] = True
        # Mask out padding in completion region
        comp_mask = comp_mask & (full_ids != self.processor.tokenizer.pad_token_id)
        return full_ids, comp_mask

    def _compute_rewards(
        self,
        prompts: list[list[dict]],
        completions: list[str],
        examples: list[dict],
    ) -> torch.Tensor:
        """Run the reward function and return a tensor of rewards."""
        # Adapt to TRL-style reward if needed
        rewards = self.reward_fn(
            prompts=prompts,
            completions=[[{"role": "assistant", "content": c}] for c in completions],
            **{k: [ex[k] for ex in examples] for k in examples[0].keys()},
        )
        return torch.tensor(rewards, dtype=torch.float32, device=self.policy.device)

    def train_step(
        self,
        batch: dict[str, Any],
    ) -> dict[str, float]:
        """Single PPO update step.

        Args:
            batch: Dict with ``prompts``, ``images``, and ground-truth columns.

        Returns:
            Dict of scalar metrics.
        """
        prompts = batch["prompts"]
        images = batch["images"]
        examples = batch["examples"]

        # 1. Tokenize prompts
        prompt_inputs = self._tokenize_prompts(prompts, images)

        # 2. Generate completions (no grad)
        with torch.no_grad():
            full_ids, comp_mask = self._generate_completions(prompt_inputs)
            completions_decoded = self.processor.batch_decode(
                full_ids[:, prompt_inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )

            # 3. Compute rewards
            rewards = self._compute_rewards(prompts, completions_decoded, examples)
            # Simple baseline: subtract mean reward
            advantages = rewards - rewards.mean()

            # 4. Ref model log probs
            ref_log_probs = compute_log_probs(
                self.ref_policy.model,
                full_ids,
                attention_mask=(full_ids != self.processor.tokenizer.pad_token_id).long(),
                pixel_values=prompt_inputs.get("pixel_values"),
                image_grid_thw=prompt_inputs.get("image_grid_thw"),
            )

        # 5. Policy log probs (with grad)
        policy_log_probs = compute_log_probs(
            self.policy.model,
            full_ids,
            attention_mask=(full_ids != self.processor.tokenizer.pad_token_id).long(),
            pixel_values=prompt_inputs.get("pixel_values"),
            image_grid_thw=prompt_inputs.get("image_grid_thw"),
        )

        # 6. Masked log-prob ratio (only over completion tokens)
        # log_probs shape: (batch, seq_len-1); comp_mask shape: (batch, seq_len)
        # Align: comp_mask[:, 1:] corresponds to predictions for tokens 1..
        comp_mask_shifted = comp_mask[:, 1:]
        log_ratio = (policy_log_probs - ref_log_probs) * comp_mask_shifted
        ratio = torch.exp(log_ratio.sum(dim=1))  # (batch,)

        # 7. PPO clipped surrogate loss
        clipped_ratio = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range)
        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

        # 8. KL penalty (approximate via mean log-ratio)
        kl_penalty = masked_mean(log_ratio.sum(dim=1), comp_mask_shifted.any(dim=1))
        loss = policy_loss + self.kl_coef * kl_penalty

        # 9. Update
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.policy.model.parameters() if p.requires_grad],
            max_norm=1.0,
        )
        self.optimizer.step()

        return {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "kl_penalty": kl_penalty.item(),
            "mean_reward": rewards.mean().item(),
        }

    def train(
        self,
        dataloader: DataLoader,
        num_epochs: int = 3,
        max_steps: int | None = None,
        logger=None,
    ) -> None:
        """Run training loop."""
        global_step = 0
        for epoch in range(num_epochs):
            for step, batch in enumerate(dataloader):
                metrics = self.train_step(batch)
                if logger is not None:
                    logger.log_step(step=global_step, epoch=epoch, metrics=metrics)
                if step % 10 == 0:
                    print(f"Epoch {epoch} Step {global_step}: {metrics}")
                global_step += 1
                if max_steps is not None and global_step >= max_steps:
                    print(f"Reached max_steps {max_steps}. Stopping.")
                    return

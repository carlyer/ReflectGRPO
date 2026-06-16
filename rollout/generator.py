from typing import Any, Callable

from model.vlm_policy import VLMPolicy


class RolloutGenerator:
    """Generate K responses per prompt for GRPO group sampling."""

    def __init__(self, policy: VLMPolicy):
        self.policy = policy

    def generate_group(
        self,
        messages: list[list[dict]],
        images: list[Any] | None = None,
        group_size: int = 8,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> list[list[str]]:
        """Generate ``group_size`` responses for each prompt in the batch.

        Args:
            messages: List of chat-message lists (one per prompt).
            images: Optional list of PIL Images.
            group_size: Number of responses to generate per prompt (K).
            max_new_tokens: Generation limit.
            temperature: Sampling temperature.
            top_p: Nucleus sampling p.

        Returns:
            A list of length ``len(messages)``, each element is a list of
            ``group_size`` generated strings.
        """
        # For simplicity we call generate with num_return_sequences=group_size.
        # This works best for batch_size=1; for larger batches we loop.
        all_responses: list[list[str]] = []
        for msgs, img in zip(messages, images or [None] * len(messages)):
            imgs = [img] if img is not None else None
            responses = self.policy.generate(
                messages=[msgs],
                images=imgs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                num_return_sequences=group_size,
            )
            all_responses.append(responses)
        return all_responses

    def generate_single(
        self,
        messages: list[list[dict]],
        images: list[Any] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> list[str]:
        """Generate one response per prompt (convenience wrapper)."""
        return self.policy.generate(
            messages=messages,
            images=images,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            num_return_sequences=1,
        )

    def generate_group_with_reflection(
        self,
        messages: list[list[dict]],
        images: list[Any] | None = None,
        group_size: int = 8,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> list[list[str]]:
        """Generate group responses that include reflection text."""
        return self.generate_group(
            messages=messages,
            images=images,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def generate_single_with_reflection(
        self,
        messages: list[list[dict]],
        images: list[Any] | None = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> list[str]:
        """Generate a single response that includes reflection text."""
        return self.generate_single(
            messages=messages,
            images=images,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

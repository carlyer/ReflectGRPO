import os
from typing import Any

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


DEFAULT_MODEL_PATH = "/ssd1/liuhanye/workspace/Qwen/Qwen2.5-VL-7B-Instruct"


class VLMPolicy:
    """Wrapper around Qwen2.5-VL for policy model and reference model."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        device_map: str | None = "auto",
        torch_dtype: torch.dtype = torch.float16,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        self.model_path = model_path
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": torch_dtype,
        }
        if device_map is not None:
            kwargs["device_map"] = device_map
        if load_in_8bit:
            kwargs["load_in_8bit"] = True
        if load_in_4bit:
            kwargs["load_in_4bit"] = True

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            **kwargs,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

    def generate(
        self,
        messages: list[list[dict]],
        images: list[Any] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
        num_return_sequences: int = 1,
    ) -> list[str]:
        """Generate text responses from batched chat messages.

        Args:
            messages: List of chat-message lists (one per sample).
            images: Optional list of PIL Images; if None, images are assumed
                to already be referenced inside ``messages`` content blocks.
            max_new_tokens: Maximum new tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling p.
            do_sample: Whether to sample.
            num_return_sequences: Number of sequences to generate per prompt.

        Returns:
            List of decoded strings (length = len(messages) * num_return_sequences).
        """
        texts = [
            self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            for msgs in messages
        ]

        if images is not None:
            inputs = self.processor(
                text=texts,
                images=images,
                return_tensors="pt",
                padding=True,
            )
        else:
            inputs = self.processor(
                text=texts,
                return_tensors="pt",
                padding=True,
            )

        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        # Remove prompt tokens from output
        prompt_lengths = inputs["input_ids"].shape[1]
        if num_return_sequences > 1:
            prompt_lengths = prompt_lengths  # generate repeats prompts internally
            generated_ids = output_ids
        else:
            generated_ids = output_ids[:, prompt_lengths:]

        # When num_return_sequences > 1, output_ids already excludes prompt
        if num_return_sequences > 1:
            # For multiple return sequences, HF generate returns full sequences
            # but for num_return_sequences > 1 with batch > 1 it gets tricky.
            # Simpler: decode everything and strip manually if needed.
            decoded = self.processor.batch_decode(output_ids, skip_special_tokens=True)
            # Strip the assistant turn prefix that may appear
            prefix = "assistant\n"
            cleaned = []
            for d in decoded:
                if prefix in d:
                    cleaned.append(d.split(prefix, 1)[-1].strip())
                else:
                    cleaned.append(d.strip())
            return cleaned

        decoded = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return [d.strip() for d in decoded]

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass returning logits. Used for computing log-probs during training."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            return_dict=True,
        )
        return outputs.logits

    def save_pretrained(self, save_path: str) -> None:
        """Save model and processor."""
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.processor.save_pretrained(save_path)

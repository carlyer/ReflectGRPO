import re
from typing import Any

import torch


# ---------------------------------------------------------------------------
# Correctness Reward
# ---------------------------------------------------------------------------

def extract_choice_letter(text: str) -> str | None:
    """Extract the first uppercase letter A-D/E from generated text."""
    if not text:
        return None
    text = text.strip()
    # Direct single-letter answer
    if len(text) == 1 and text.upper() in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        return text.upper()
    # Look for patterns like "Answer: A" or "The answer is A"
    m = re.search(r"[Aa]nswer\s*[:is]*\s*([A-Z])", text)
    if m:
        return m.group(1).upper()
    # Fallback: first capital letter in the text
    m = re.search(r"[A-Z]", text)
    if m:
        return m.group(0)
    return None


def correctness_reward(responses: list[str], examples: list[dict]) -> torch.Tensor:
    """Return 1.0 if extracted answer matches ground-truth index, else 0.0.

    Args:
        responses: Generated text strings.
        examples: Dataset examples. Must contain either ``answer`` (int index)
            or ``correct_choice_idx`` (int index).

    Returns:
        Float tensor of shape ``(len(responses),)``.
    """
    rewards = []
    for resp, ex in zip(responses, examples):
        gt = ex.get("answer")
        if gt is None:
            gt = ex.get("correct_choice_idx")
        if gt is None:
            rewards.append(0.0)
            continue

        letter = extract_choice_letter(resp)
        if letter is None:
            rewards.append(0.0)
            continue

        gt_idx = int(gt)
        pred_idx = ord(letter) - ord("A")
        rewards.append(1.0 if pred_idx == gt_idx else 0.0)

    return torch.tensor(rewards, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Multimodal Grounding Reward
# ---------------------------------------------------------------------------

_GROUNDING_KEYWORDS = [
    "because",
    "since",
    "look",
    "see",
    "image",
    "picture",
    "shows",
    "contains",
    "has",
    "in the",
    "on the",
    "at the",
]


def grounding_reward(
    responses: list[str],
    examples: list[dict] | None = None,
    min_length: int = 10,
) -> torch.Tensor:
    """Heuristic grounding reward.

    Returns +0.2 if the response contains evidence of visual reasoning
    (explanations, references to the image), 0.0 otherwise.

    Args:
        responses: Generated text strings.
        examples: Unused (kept for API consistency).
        min_length: Minimum character length to count as explanatory.

    Returns:
        Float tensor of shape ``(len(responses),)``.
    """
    rewards = []
    for resp in responses:
        resp_lower = resp.lower()
        has_keywords = any(kw in resp_lower for kw in _GROUNDING_KEYWORDS)
        is_explanatory = len(resp.strip()) >= min_length
        rewards.append(0.2 if (has_keywords and is_explanatory) else 0.0)

    return torch.tensor(rewards, dtype=torch.float32)

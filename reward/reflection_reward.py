import re
from typing import Any

import torch


# ---------------------------------------------------------------------------
# Reflection Reward
# ---------------------------------------------------------------------------

def parse_reflection(text: str) -> tuple[str | None, str | None]:
    """Split a response into (answer_part, reflection_part).

    Expected format (loose):
        Answer: A
        Reflection: I thought ... but corrected to ...

    Returns:
        (answer_text, reflection_text) either may be None.
    """
    # Try to split on explicit "Reflection:" marker
    parts = re.split(r"[Rr]eflection\s*[:\-]\s*", text, maxsplit=1)
    if len(parts) == 2:
        answer_part = parts[0].strip()
        reflection_part = parts[1].strip()
        return answer_part, reflection_part

    # Fallback: if text is long, assume latter half is reflection
    lines = text.strip().splitlines()
    if len(lines) >= 2:
        # Heuristic: first non-empty line = answer, rest = reflection
        answer_part = lines[0].strip()
        reflection_part = "\n".join(lines[1:]).strip()
        return answer_part, reflection_part

    return text, None


def reflection_reward(
    responses: list[str],
    reflections: list[str] | None = None,
    examples: list[dict] | None = None,
) -> torch.Tensor:
    """Reward when the model detects its own mistake.

    Two usage modes:
    1. ``reflections`` is provided: each element is the reflection string.
    2. ``reflections`` is None: parse reflection from ``responses`` itself.

    Heuristic for detecting a "good" reflection:
    - Contains self-correction keywords (e.g. "mistake", "wrong", "corrected").
    - Contains a contrast between an initial and final answer.

    Args:
        responses: Full generated text (or answer-only if reflections given).
        reflections: Optional separate reflection strings.
        examples: Unused (kept for API consistency).

    Returns:
        Float tensor of shape ``(len(responses),)`` with +0.3 or 0.0.
    """
    _CORRECTION_KEYWORDS = [
        "mistake",
        "wrong",
        "incorrect",
        "corrected",
        "correction",
        "realize",
        "actually",
        "should be",
        "instead of",
        "reconsider",
    ]

    rewards = []
    for i, resp in enumerate(responses):
        if reflections is not None:
            refl = reflections[i] if i < len(reflections) else None
        else:
            _, refl = parse_reflection(resp)

        if not refl:
            rewards.append(0.0)
            continue

        refl_lower = refl.lower()
        has_correction_kw = any(kw in refl_lower for kw in _CORRECTION_KEYWORDS)

        # Bonus: detect a pattern like "I first thought X, but Y"
        has_contrast = bool(re.search(r"(first|initially|thought|chose)\s+.*?(but|however|instead)", refl_lower))

        rewards.append(0.3 if (has_correction_kw or has_contrast) else 0.0)

    return torch.tensor(rewards, dtype=torch.float32)

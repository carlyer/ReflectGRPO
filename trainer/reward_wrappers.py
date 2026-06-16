"""TRL-compatible reward function wrappers.

TRL's ``GRPOTrainer`` calls reward functions with the signature::

    reward_func(
        prompts,
        completions,
        completion_ids,
        **dataset_columns,   # e.g. answer, choices, ...
    ) -> list[float | None]

where ``completions`` is a list of message lists::

    [[{"role": "assistant", "content": "..."}], ...]
"""

from typing import Any

from reward.rule_reward import correctness_reward, grounding_reward, extract_choice_letter
from reward.reflection_reward import reflection_reward, parse_reflection
from reward.consistency_reward import consistency_reward


def _extract_contents(completions: list[list[dict]]) -> list[str]:
    """Extract assistant text contents from TRL completion format."""
    return [c[0]["content"] for c in completions]


def trl_correctness_reward(
    prompts=None,
    completions=None,
    completion_ids=None,
    answer=None,
    correct_choice_idx=None,
    choices=None,
    **kwargs,
) -> list[float | None]:
    """TRL-compatible correctness reward.

    Expects either ``answer`` (int index) or ``correct_choice_idx`` in the dataset columns.
    """
    if completions is None:
        return []
    responses = _extract_contents(completions)
    num = len(responses)

    # Build example dicts for our internal reward function
    examples = []
    for i in range(num):
        ex: dict[str, Any] = {}
        if answer is not None:
            ex["answer"] = answer[i] if isinstance(answer, list) else answer
        if correct_choice_idx is not None:
            ex["correct_choice_idx"] = (
                correct_choice_idx[i] if isinstance(correct_choice_idx, list) else correct_choice_idx
            )
        examples.append(ex)

    rewards = correctness_reward(responses, examples)
    return rewards.tolist()


def trl_grounding_reward(
    prompts=None,
    completions=None,
    completion_ids=None,
    **kwargs,
) -> list[float | None]:
    """TRL-compatible multimodal grounding reward."""
    if completions is None:
        return []
    responses = _extract_contents(completions)
    rewards = grounding_reward(responses)
    return rewards.tolist()


def trl_reflection_reward(
    prompts=None,
    completions=None,
    completion_ids=None,
    **kwargs,
) -> list[float | None]:
    """TRL-compatible reflection reward."""
    if completions is None:
        return []
    responses = _extract_contents(completions)
    rewards = reflection_reward(responses)
    return rewards.tolist()


def make_combined_reward(weights: dict[str, float] | None = None):
    """Factory that returns a single TRL reward function summing all reward types.

    Args:
        weights: Dict mapping reward name to weight. If None, all weights are 1.0.

    Returns:
        A callable suitable for ``GRPOTrainer(reward_funcs=...)``.
    """
    if weights is None:
        weights = {
            "correctness": 1.0,
            "grounding": 1.0,
            "reflection": 1.0,
        }

    def combined_reward(prompts=None, completions=None, completion_ids=None, **kwargs):
        if completions is None:
            return []
        responses = _extract_contents(completions)
        num = len(responses)

        examples = []
        for i in range(num):
            ex: dict[str, Any] = {}
            if "answer" in kwargs:
                ans = kwargs["answer"]
                ex["answer"] = ans[i] if isinstance(ans, list) else ans
            if "correct_choice_idx" in kwargs:
                idx = kwargs["correct_choice_idx"]
                ex["correct_choice_idx"] = idx[i] if isinstance(idx, list) else idx
            examples.append(ex)

        total = [0.0] * num
        if weights.get("correctness", 0.0):
            for i, r in enumerate(correctness_reward(responses, examples).tolist()):
                total[i] += weights["correctness"] * r
        if weights.get("grounding", 0.0):
            for i, r in enumerate(grounding_reward(responses).tolist()):
                total[i] += weights["grounding"] * r
        if weights.get("reflection", 0.0):
            for i, r in enumerate(reflection_reward(responses).tolist()):
                total[i] += weights["reflection"] * r
        return total

    return combined_reward

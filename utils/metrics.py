"""Evaluation metrics for VLM reasoning tasks."""

from collections import Counter
from typing import Any

from reward.rule_reward import extract_choice_letter


def compute_accuracy(responses: list[str], examples: list[dict]) -> float:
    """Compute answer-level accuracy."""
    correct = 0
    total = 0
    for resp, ex in zip(responses, examples):
        gt = ex.get("answer")
        if gt is None:
            gt = ex.get("correct_choice_idx")
        if gt is None:
            continue
        letter = extract_choice_letter(resp)
        if letter is None:
            continue
        pred_idx = ord(letter) - ord("A")
        if pred_idx == int(gt):
            correct += 1
        total += 1
    return correct / total if total > 0 else 0.0


def compute_hallucination_rate(responses: list[str], examples: list[dict] | None = None) -> float:
    """Heuristic hallucination detection.

    Currently flags responses that mention objects not supported by the image.
    Since we don't have an object detector, we use a simple proxy:
    responses that contain many proper nouns or specific entity names
    without referencing the image are flagged.

    A simpler heuristic: if the response is very short (single letter),
    it's unlikely to hallucinate. If it's long but contains no visual
    references ("image", "picture", "shows"), flag as potential hallucination.
    """
    if not responses:
        return 0.0

    visual_refs = {"image", "picture", "photo", "shows", "contains", "seen", "visible"}
    flagged = 0
    for resp in responses:
        resp_lower = resp.lower()
        has_visual = any(v in resp_lower for v in visual_refs)
        # Long response without visual references = possible hallucination
        if len(resp.split()) > 15 and not has_visual:
            flagged += 1
    return flagged / len(responses)


def compute_consistency(group_responses: list[list[str]]) -> float:
    """Compute group answer consistency (agreement rate).

    Args:
        group_responses: List of groups, each group is a list of responses.

    Returns:
        Average majority-vote ratio across groups.
    """
    if not group_responses:
        return 0.0

    scores = []
    for group in group_responses:
        letters = [extract_choice_letter(r) for r in group]
        valid = [l for l in letters if l is not None]
        if not valid:
            continue
        counter = Counter(valid)
        majority_count = counter.most_common(1)[0][1]
        scores.append(majority_count / len(valid))
    return sum(scores) / len(scores) if scores else 0.0


def evaluate_batch(responses: list[str], examples: list[dict]) -> dict[str, float]:
    """Compute all metrics for a batch of responses."""
    return {
        "accuracy": compute_accuracy(responses, examples),
        "hallucination_rate": compute_hallucination_rate(responses, examples),
    }

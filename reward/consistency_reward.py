import torch


def consistency_reward(group_responses: list[list[str]]) -> torch.Tensor:
    """Compute intra-group consistency reward for GRPO.

    For multiple-choice answers we map each response to a choice index
    (A=0, B=1, ...) and reward answers that agree with the **majority**
    choice within their group.

    Args:
        group_responses: List of groups, each group is a list of
            generated strings (length = group_size).

    Returns:
        Float tensor of shape ``(num_groups, group_size)``.
        Entries are +0.1 if the response matches the group majority,
        0.0 otherwise.
    """
    from reward.rule_reward import extract_choice_letter

    all_rewards = []
    for group in group_responses:
        # Map each response to a choice index
        indices = []
        for resp in group:
            letter = extract_choice_letter(resp)
            if letter is None:
                indices.append(-1)
            else:
                indices.append(ord(letter) - ord("A"))

        # Find majority choice (ignore unparseable -1)
        valid = [idx for idx in indices if idx >= 0]
        if not valid:
            all_rewards.append([0.0] * len(group))
            continue

        # Simple majority vote
        from collections import Counter
        counter = Counter(valid)
        majority_idx, _ = counter.most_common(1)[0]

        group_rewards = [0.1 if idx == majority_idx else 0.0 for idx in indices]
        all_rewards.append(group_rewards)

    # Flatten to match the typical GRPO sample ordering
    flat = [r for group in all_rewards for r in group]
    return torch.tensor(flat, dtype=torch.float32)

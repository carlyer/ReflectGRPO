import os

import pandas as pd
from datasets import Dataset, DatasetDict, Image


DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "datasets", "A-OKVQA", "data")


def load_aokvqa(split: str = "train") -> Dataset:
    """Load A-OKVQA from local parquet files.

    Args:
        split: One of "train", "validation", "test".

    Returns:
        A HuggingFace ``datasets.Dataset`` with columns including
        image (PIL.Image), question, choices, correct_choice_idx, direct_answers, rationales.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split: {split}")

    candidates = sorted([
        p for p in os.listdir(DATA_ROOT)
        if p.startswith(split) and p.endswith(".parquet")
    ])
    if not candidates:
        raise FileNotFoundError(f"No parquet found for split '{split}' in {DATA_ROOT}")

    dfs = [pd.read_parquet(os.path.join(DATA_ROOT, c)) for c in candidates]
    df = pd.concat(dfs, ignore_index=True)

    # Keep image as bytes dict (datasets.Image will decode it)
    df["choices"] = df["choices"].apply(lambda x: x.tolist() if hasattr(x, "tolist") else list(x))

    ds = Dataset.from_pandas(df)
    ds = ds.cast_column("image", Image())
    ds = ds.filter(lambda ex: ex["image"] is not None)

    # Add prompt column for TRL GRPOTrainer
    def _add_prompt(example):
        example["prompt"] = format_aokvqa_prompt(example, reflection=False)
        return example

    ds = ds.map(_add_prompt)
    return ds


def get_aokvqa_dataset_dict() -> DatasetDict:
    """Return a ``DatasetDict`` with train/validation/test splits."""
    splits = {}
    for split in ["train", "validation", "test"]:
        try:
            splits[split] = load_aokvqa(split)
        except FileNotFoundError:
            continue
    return DatasetDict(splits)


def format_aokvqa_prompt(example: dict, reflection: bool = False) -> list[dict]:
    """Convert a raw A-OKVQA example into Qwen2.5-VL chat messages.

    Args:
        example: Dataset row dict.
        reflection: If True, append instruction to generate reflection.
    """
    choices = example.get("choices", [])
    choices_text = "\n".join([f"{chr(65 + i)}. {c}" for i, c in enumerate(choices)])
    question = example.get("question", "")

    content = f"Question: {question}\nChoices:\n{choices_text}\n"
    if reflection:
        content += (
            "First provide your answer, then write a reflection analyzing "
            "whether your answer might be wrong and how you corrected it."
        )
    else:
        content += "Answer with the letter only."

    return [
        {
            "role": "user",
            "content": content,
        }
    ]

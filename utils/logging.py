"""Structured training logger.

Supports both console output and JSON-line file logging for easy downstream
analysis.
"""

import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Any


class TrainingLogger:
    """Simple file + console logger for RL training runs."""

    def __init__(self, log_dir: str, run_name: str | None = None):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.run_name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f"{self.run_name}.jsonl")
        self._step = 0
        self._epoch = 0

    def log_step(self, step: int, epoch: int, metrics: dict[str, Any]) -> None:
        """Log a single training step with scalar metrics."""
        self._step = step
        self._epoch = epoch
        record = {
            "step": step,
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            **metrics,
        }
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_text(self, step: int, key: str, text: str) -> None:
        """Log a text sample (e.g. generated completion) to a separate file."""
        text_file = os.path.join(self.log_dir, f"{self.run_name}_{key}.txt")
        with open(text_file, "a", encoding="utf-8") as f:
            f.write(f"--- step {step} ---\n{text}\n\n")

    def print_summary(self, metrics: dict[str, Any]) -> None:
        """Pretty-print a metrics dict to stdout."""
        lines = " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
        print(f"[Epoch {self._epoch} Step {self._step}] {lines}")


class MetricsAggregator:
    """Aggregate per-step metrics and compute running means."""

    def __init__(self):
        self._history: dict[str, list[float]] = defaultdict(list)

    def add(self, metrics: dict[str, float]) -> None:
        for k, v in metrics.items():
            self._history[k].append(float(v))

    def mean(self, key: str, last_n: int | None = None) -> float:
        vals = self._history.get(key, [])
        if not vals:
            return 0.0
        window = vals[-last_n:] if last_n else vals
        return sum(window) / len(window)

    def get(self, key: str) -> list[float]:
        return list(self._history.get(key, []))

    def reset(self) -> None:
        self._history.clear()

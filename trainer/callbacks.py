"""Custom TrainerCallbacks for structured metric logging.

Usage with GRPOTrainer:
    from trainer.callbacks import MetricsLoggerCallback
    trainer = GRPOTrainer(..., callbacks=[MetricsLoggerCallback("logs/metrics.csv")])
"""

import csv
import os
import time
from typing import Any

import torch
from transformers import TrainerCallback


class MetricsLoggerCallback(TrainerCallback):
    """Logs key training metrics to a structured CSV/JSONL file separate from stdout.

    This avoids interference from tqdm progress bars and provides a clean
    time-series dataset for later analysis and plotting.
    """

    # Metrics to capture from TRL log dicts (if present)
    GRPO_KEYS = [
        "loss",
        "grad_norm",
        "learning_rate",
        "reward_std",
        "reward",
        "frac_reward_zero_std",
        "entropy",
        "num_tokens",
        "completions/mean_length",
        "completions/max_length",
        "completions/clipped_ratio",
        "clip_ratio/low_mean",
        "clip_ratio/high_mean",
        "clip_ratio/region_mean",
        "step_time",
    ]

    def __init__(self, log_file: str, mode: str = "csv"):
        """
        Args:
            log_file: Path to the output file.
            mode: ``"csv"`` or ``"jsonl"``.
        """
        self.log_file = log_file
        self.mode = mode.lower()
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        self._header_written = False
        self._start_time = time.time()

    def _get_gpu_memory_mb(self) -> float:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 ** 2)
        return 0.0

    def _write_csv(self, row: dict[str, Any]):
        with open(self.log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)

    def _write_jsonl(self, row: dict[str, Any]):
        import json
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        step = state.global_step
        epoch = logs.get("epoch", getattr(state, "epoch", ""))

        row: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "wall_time_sec": round(time.time() - self._start_time, 2),
            "step": step,
            "epoch": epoch,
        }

        # Pull known GRPO/TRL metrics
        for key in self.GRPO_KEYS:
            row[key.replace("/", "_")] = logs.get(key, "")

        # Hardware telemetry
        row["peak_gpu_memory_mb"] = self._get_gpu_memory_mb()

        # Derive throughput if possible
        if "num_tokens" in logs and "step_time" in logs:
            st = logs["step_time"]
            nt = logs["num_tokens"]
            try:
                row["tokens_per_sec"] = round(float(nt) / float(st), 2) if float(st) > 0 else 0
            except Exception:
                row["tokens_per_sec"] = ""

        if self.mode == "csv":
            self._write_csv(row)
        else:
            self._write_jsonl(row)

    def on_train_end(self, args, state, control, **kwargs):
        # Reset peak memory tracker for next run
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()


class PPOMetricsLogger:
    """Simple file-based logger for the custom PPO loop (not a HF Callback).

    Usage inside SimplePPOTrainer.train_step/train:
        logger = PPOMetricsLogger("logs/ppo_metrics.csv")
        logger.log_step(step=global_step, epoch=epoch, metrics={"loss": ..., "reward_std": ...})
    """

    def __init__(self, log_file: str, mode: str = "csv"):
        self.log_file = log_file
        self.mode = mode.lower()
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        self._header_written = False
        self._start_time = time.time()

    def _get_gpu_memory_mb(self) -> float:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 ** 2)
        return 0.0

    def log_step(self, step: int, epoch: int, metrics: dict[str, Any]):
        row = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "wall_time_sec": round(time.time() - self._start_time, 2),
            "step": step,
            "epoch": epoch,
        }
        # Flatten incoming metrics
        for k, v in metrics.items():
            row[k.replace("/", "_")] = v
        row["peak_gpu_memory_mb"] = self._get_gpu_memory_mb()

        if self.mode == "csv":
            with open(self.log_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not self._header_written:
                    writer.writeheader()
                    self._header_written = True
                writer.writerow(row)
        else:
            import json
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

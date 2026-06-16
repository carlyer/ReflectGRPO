"""Tests for Phase 4: logging, metrics, and evaluation utilities.

Usage:
    cd /ssd1/liuhanye/workspace/GRPO
    /ssd3/liuhanye/envs/grpo/bin/python tests/test_phase4.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.logging import TrainingLogger, MetricsAggregator
from utils.metrics import (
    compute_accuracy,
    compute_hallucination_rate,
    compute_consistency,
    evaluate_batch,
)


def test_training_logger():
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = TrainingLogger(log_dir=tmpdir, run_name="test_run")
        logger.log_step(step=0, epoch=0, metrics={"loss": 1.5, "reward": 0.3})
        logger.log_step(step=1, epoch=0, metrics={"loss": 1.2, "reward": 0.5})
        logger.log_text(step=0, key="completions", text="Answer: A")

        assert os.path.exists(logger.log_file)
        with open(logger.log_file, "r") as f:
            lines = f.readlines()
        assert len(lines) == 2
        print("[TrainingLogger] OK")


def test_metrics_aggregator():
    agg = MetricsAggregator()
    agg.add({"loss": 1.0, "reward": 0.5})
    agg.add({"loss": 0.8, "reward": 0.6})
    assert abs(agg.mean("loss") - 0.9) < 1e-6
    assert abs(agg.mean("reward") - 0.55) < 1e-6
    print("[MetricsAggregator] OK")


def test_compute_accuracy():
    responses = ["A", "B", "The answer is C"]
    examples = [{"answer": 0}, {"answer": 1}, {"answer": 2}]
    acc = compute_accuracy(responses, examples)
    assert acc == 1.0

    responses2 = ["B", "A"]
    examples2 = [{"answer": 0}, {"answer": 0}]
    acc2 = compute_accuracy(responses2, examples2)
    assert acc2 == 0.5
    print("[compute_accuracy] OK")


def test_compute_hallucination_rate():
    # Short answers should not be flagged
    responses1 = ["A", "B", "C"]
    rate1 = compute_hallucination_rate(responses1)
    assert rate1 == 0.0

    # Long answer without visual references should be flagged
    responses2 = [
        "A",
        "I think the answer is B because of historical reasons and political context that shaped the region over centuries."
    ]
    rate2 = compute_hallucination_rate(responses2)
    assert rate2 == 0.5
    print("[compute_hallucination_rate] OK")


def test_compute_consistency():
    groups = [
        ["A", "A", "A", "B"],
        ["C", "C", "C"],
    ]
    cons = compute_consistency(groups)
    # Group 1: 3/4 agree, Group 2: 3/3 agree -> mean = (0.75 + 1.0) / 2 = 0.875
    assert abs(cons - 0.875) < 1e-6
    print("[compute_consistency] OK")


def test_evaluate_batch():
    responses = ["A", "B"]
    examples = [{"answer": 0}, {"answer": 1}]
    metrics = evaluate_batch(responses, examples)
    assert metrics["accuracy"] == 1.0
    assert "hallucination_rate" in metrics
    print("[evaluate_batch] OK")


if __name__ == "__main__":
    test_training_logger()
    test_metrics_aggregator()
    test_compute_accuracy()
    test_compute_hallucination_rate()
    test_compute_consistency()
    test_evaluate_batch()
    print("\nAll Phase 4 tests passed.")

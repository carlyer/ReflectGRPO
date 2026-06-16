"""Monitor training logs for key metrics.

Usage:
    # One-shot summary
    /ssd3/liuhanye/envs/grpo/bin/python scripts/monitor.py --log logs/exp_a_grpo_base.log

    # Watch mode (auto-refresh every 30s)
    /ssd3/liuhanye/envs/grpo/bin/python scripts/monitor.py --log logs/exp_a_grpo_base.log --watch

    # Check multiple experiments
    /ssd3/liuhanye/envs/grpo/bin/python scripts/monitor.py --log logs/*.log
"""

import argparse
import ast
import glob
import os
import re
import sys
import time
from datetime import datetime


def parse_log_line(line: str) -> dict | None:
    """Try to parse a TRL dict-style log line."""
    line = line.strip()
    if not line:
        return None
    # TRL prints dicts with single quotes; try to eval safely
    if line.startswith("{") and line.endswith("}"):
        try:
            return ast.literal_eval(line)
        except (SyntaxError, ValueError):
            return None
    return None


def extract_metrics(log_path: str) -> list[dict]:
    """Extract all parsed metric dicts from a log file."""
    metrics = []
    if not os.path.exists(log_path):
        return metrics
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = parse_log_line(line)
            if m is not None:
                metrics.append(m)
    return metrics


def summarize_metrics(metrics: list[dict]) -> dict:
    """Summarize a list of metric dicts."""
    if not metrics:
        return {}
    latest = metrics[-1]
    # Try to find best (lowest) loss and highest reward_std
    losses = [float(m["loss"]) for m in metrics if "loss" in m and m["loss"] not in (None, "")]
    reward_stds = [float(m["reward_std"]) for m in metrics if "reward_std" in m and m["reward_std"] not in (None, "")]
    rewards = [float(m.get("reward", m.get("rewards/combined_reward/mean", 0))) for m in metrics]

    summary = {
        "total_steps": len(metrics),
        "latest": latest,
    }
    if losses:
        summary["loss_min"] = min(losses)
        summary["loss_latest"] = losses[-1]
    if reward_stds:
        summary["reward_std_max"] = max(reward_stds)
        summary["reward_std_latest"] = reward_stds[-1]
        summary["reward_std_positive_steps"] = sum(1 for r in reward_stds if r > 1e-6)
    if rewards:
        summary["reward_mean_latest"] = rewards[-1]
    return summary


def print_summary(log_path: str, metrics: list[dict]):
    name = os.path.basename(log_path)
    summary = summarize_metrics(metrics)
    print(f"\n{'='*60}")
    print(f"Log: {name}")
    print(f"{'='*60}")
    if not metrics:
        print("  No metrics found yet.")
        return

    print(f"  Parsed steps: {summary.get('total_steps', 0)}")
    if "loss_latest" in summary:
        print(f"  Loss (latest): {summary['loss_latest']:.4f}  (min: {summary['loss_min']:.4f})")
    if "reward_std_latest" in summary:
        rs = summary["reward_std_latest"]
        rs_max = summary["reward_std_max"]
        pos = summary.get("reward_std_positive_steps", 0)
        status = "OK" if rs > 1e-6 else "WARNING: reward_std == 0"
        print(f"  Reward std (latest): {rs:.4f}  (max: {rs_max:.4f})  {status}")
        print(f"  Steps with reward_std > 0: {pos}/{summary['total_steps']}")
    if "reward_mean_latest" in summary:
        print(f"  Reward mean (latest): {summary['reward_mean_latest']:.4f}")

    # Show last 3 steps
    print(f"\n  Last 3 steps:")
    for m in metrics[-3:]:
        step = m.get("epoch", "?")
        loss = m.get("loss", "?")
        rs = m.get("reward_std", "?")
        print(f"    step={step}  loss={loss}  reward_std={rs}")


def main():
    parser = argparse.ArgumentParser(description="Monitor training logs")
    parser.add_argument("--log", nargs="+", required=True, help="Path(s) to log file(s). Supports globs.")
    parser.add_argument("--watch", action="store_true", help="Keep watching and refresh")
    parser.add_argument("--interval", type=int, default=30, help="Refresh interval in seconds (watch mode)")
    args = parser.parse_args()

    log_paths = []
    for pattern in args.log:
        expanded = glob.glob(pattern)
        if expanded:
            log_paths.extend(expanded)
        elif os.path.exists(pattern):
            log_paths.append(pattern)

    if not log_paths:
        print("No log files found.")
        sys.exit(1)

    log_paths = sorted(set(log_paths))

    while True:
        os.system("clear" if os.name != "nt" else "cls")
        print(f"Monitor update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        for lp in log_paths:
            metrics = extract_metrics(lp)
            print_summary(lp, metrics)
        if not args.watch:
            break
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped.")
            break


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Run Task 1 (build model) then Task 2 (evaluation). Writes to output/task_1, output/task_2,
and copies predictions/metrics to output/ for backward compatibility.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_1.train_model import main as run_task1
from task_2.run_evaluation import main as run_task2

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description="Train renewal model and write test predictions (Task 1 + Task 2)")
    p.add_argument("--conversations_train_json", type=str, default="data/conversations_train.json")
    p.add_argument("--conversations_test_json", type=str, default="data/conversations_test.json")
    p.add_argument("--db_path", type=str, default="data/resident_database.db")
    p.add_argument("--output_dir", type=str, default="output")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--text_mode", type=str, default="full", choices=["full", "pre_decision"])
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    # Patch sys.argv so task scripts see our args
    sys.argv = [
        "train_model.py",
        "--conversations_train_json", args.conversations_train_json,
        "--conversations_test_json", args.conversations_test_json,
        "--db_path", args.db_path,
        "--output_dir", args.output_dir,
        "--seed", str(args.seed),
        "--text_mode", args.text_mode,
    ]
    t0 = time.perf_counter()
    run_task1()
    sys.argv = [
        "run_evaluation.py",
        "--output_dir", args.output_dir,
        "--threshold", str(args.threshold),
    ]
    run_task2()
    elapsed = time.perf_counter() - t0
    logger.info("Pipeline completed in %.1f s", elapsed)

    base = Path(args.output_dir)
    task2 = base / "task_2"
    if task2.exists():
        for name in ("predictions.csv", "metrics.json", "run_config.json"):
            src = task2 / name
            if src.exists():
                dst = base / name
                shutil.copy2(src, dst)
                logger.info("Copied %s -> %s", src, dst)


if __name__ == "__main__":
    main()

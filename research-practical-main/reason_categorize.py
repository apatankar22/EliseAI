#!/usr/bin/env python3
"""
Run Task 3 (Reason Categorization). Writes to output/task_3 and copies
reason_predictions_train.csv and reason_summary.json to output/ for backward compatibility.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_3.run_reason_categorize import main as run_task3


def main() -> None:
    p = argparse.ArgumentParser(description="Reason categorization pipeline (Task 3)")
    p.add_argument("--conversations_train_json", type=str, default="data/conversations_train.json")
    p.add_argument("--conversations_test_json", type=str, default="data/conversations_test.json")
    p.add_argument("--db_path", type=str, default="data/resident_database.db")
    p.add_argument("--output_dir", type=str, default="output")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--embedding_model", type=str, default="thenlper/gte-base")
    args = p.parse_args()

    sys.argv = [
        "run_reason_categorize.py",
        "--conversations_train_json", args.conversations_train_json,
        "--conversations_test_json", args.conversations_test_json,
        "--db_path", args.db_path,
        "--output_dir", args.output_dir,
        "--seed", str(args.seed),
        "--embedding_model", args.embedding_model,
    ]
    run_task3()

    base = Path(args.output_dir)
    task3_dir = base / "task_3"
    if task3_dir.exists():
        for name in ("reason_predictions_train.csv", "reason_summary.json"):
            src = task3_dir / name
            if src.exists():
                shutil.copy2(src, base / name)


if __name__ == "__main__":
    main()

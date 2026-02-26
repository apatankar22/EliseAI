#!/usr/bin/env python3
"""
Task 2 — Model Evaluation.
Load model and artifacts from Task 1; run evaluation; write metrics and predictions CSV.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from task_2 import evaluate

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description="Task 2: Model evaluation and test predictions")
    p.add_argument("--output_dir", type=str, default="output")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    base_out = Path(args.output_dir)
    task1_dir = base_out / "task_1"
    out_dir = base_out / "task_2"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (task1_dir / "model.joblib").exists():
        raise FileNotFoundError(f"Run Task 1 first. Missing {task1_dir / 'model.joblib'}")

    model = joblib.load(task1_dir / "model.joblib")
    X_train = pd.read_pickle(task1_dir / "X_train.pkl")
    y_train = pd.read_pickle(task1_dir / "y_train.pkl")
    X_test = pd.read_pickle(task1_dir / "X_test.pkl")

    metrics = evaluate.evaluate_model(model, X_train, y_train.values, seed=42)
    metrics["n_train"] = len(X_train)
    metrics["n_test"] = len(X_test)
    metrics["n_features"] = len([c for c in X_train.columns if c not in ("resident_id", "unit_number")])
    evaluate.write_metrics(metrics, out_dir / "metrics.json")

    pred_df = evaluate.predict_test(model, X_test, threshold=args.threshold)
    evaluate.write_predictions_csv(pred_df, out_dir / "predictions.csv")

    with open(task1_dir / "run_config.json") as f:
        import json
        task1_config = json.load(f)
    run_config = {
        "task": "task_2",
        "output_dir": args.output_dir,
        "threshold": args.threshold,
        "task_1_config": task1_config,
    }
    evaluate.write_run_config(run_config, out_dir / "run_config.json")

    logger.info("Task 2 completed — metrics and predictions saved to %s", out_dir)


if __name__ == "__main__":
    main()

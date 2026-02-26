#!/usr/bin/env python3
"""
Task 1 — Build a Renewal Prediction Model.
Train on train split; save model and artifacts for Task 2 (evaluation).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data_loading, features
from task_1 import model as task1_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def main() -> None:
    p = argparse.ArgumentParser(description="Task 1: Build renewal prediction model")
    p.add_argument("--conversations_train_json", type=str, default="data/conversations_train.json")
    p.add_argument("--conversations_test_json", type=str, default="data/conversations_test.json")
    p.add_argument("--db_path", type=str, default="data/resident_database.db")
    p.add_argument("--output_dir", type=str, default="output")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--text_mode", type=str, default="full", choices=["full", "pre_decision"])
    args = p.parse_args()

    set_seeds(args.seed)
    base_out = Path(args.output_dir)
    out_dir = base_out / "task_1"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    raw_train = data_loading.load_conversations_raw(args.conversations_train_json)
    raw_test = data_loading.load_conversations_raw(args.conversations_test_json)
    conv_train = data_loading.load_conversations_json(args.conversations_train_json, text_mode=args.text_mode)
    conv_test = data_loading.load_conversations_json(args.conversations_test_json, text_mode=args.text_mode)
    tables = data_loading.load_db(args.db_path)

    X_train, y_train, X_test = features.build_dataset(tables, conv_train, conv_test, raw_train, raw_test)
    y_train_vals = y_train.values

    trained_model, p_train = task1_model.train_model(X_train, y_train_vals, seed=args.seed)

    joblib.dump(trained_model, out_dir / "model.joblib")
    pd.to_pickle(X_train, out_dir / "X_train.pkl")
    pd.to_pickle(pd.Series(y_train_vals, index=X_train["resident_id"]), out_dir / "y_train.pkl")
    pd.to_pickle(X_test, out_dir / "X_test.pkl")
    with open(out_dir / "run_config.json", "w") as f:
        import json
        json.dump({
            "task": "task_1",
            "conversations_train_json": args.conversations_train_json,
            "conversations_test_json": args.conversations_test_json,
            "db_path": args.db_path,
            "output_dir": args.output_dir,
            "seed": args.seed,
            "text_mode": args.text_mode,
        }, f, indent=2)

    elapsed = time.perf_counter() - t0
    logger.info("Task 1 completed in %.1f s — model and artifacts saved to %s", elapsed, out_dir)


if __name__ == "__main__":
    main()

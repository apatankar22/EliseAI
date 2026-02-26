#!/usr/bin/env python3
"""
Task 3 — Reason Categorization.
Train reason classifier and output category predictions + summary stats.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data_loading, features
from task_3 import reason_categorize as rc

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description="Task 3: Reason categorization pipeline")
    p.add_argument("--conversations_train_json", type=str, default="data/conversations_train.json")
    p.add_argument("--conversations_test_json", type=str, default="data/conversations_test.json")
    p.add_argument("--db_path", type=str, default="data/resident_database.db")
    p.add_argument("--output_dir", type=str, default="output")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--embedding_model", type=str, default="thenlper/gte-base")
    args = p.parse_args()

    np.random.seed(args.seed)
    base_out = Path(args.output_dir)
    out_dir = base_out / "task_3"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = str(out_dir / ".cache" / "huggingface")
    if not os.environ.get("HUGGINGFACE_HUB_CACHE"):
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(out_dir / ".cache" / "huggingface")

    run_config = {
        "task": "task_3",
        "conversations_train_json": args.conversations_train_json,
        "conversations_test_json": args.conversations_test_json,
        "db_path": args.db_path,
        "output_dir": args.output_dir,
        "seed": args.seed,
        "embedding_model": args.embedding_model,
    }
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(run_config, f, indent=2)

    t0 = time.perf_counter()
    raw_train = data_loading.load_conversations_raw(args.conversations_train_json)
    conv_train = data_loading.load_conversations_json(args.conversations_train_json)
    tables = data_loading.load_db(args.db_path)
    renewed = data_loading.build_train_labels(tables)
    reason_df = rc.build_reason_dataset(conv_train, raw_train, renewed)

    if len(reason_df) == 0:
        logger.warning("No non-renewal residents; writing empty outputs")
        reason_df.to_csv(out_dir / "reason_predictions_train.csv", index=False)
        with open(out_dir / "reason_summary.json", "w") as f:
            json.dump({"count_per_category": {}, "macro_f1_val": 0.0}, f, indent=2)
        return

    model = rc.load_embeddings_model(args.embedding_model)
    embeddings = rc.compute_embeddings(reason_df["reason_text"].tolist(), model)
    residents_train = tables["residents_train"].copy()
    residents_train["resident_id"] = residents_train["resident_id"].astype(str).str.strip()
    ref_dates = features._reference_dates_series(conv_train, residents_train)
    mh_agg = features.build_maintenance_features(
        tables["maintenance_history_train"],
        residents_train["resident_id"],
        ref_dates,
    )
    rc.run_reason_pipeline(reason_df, embeddings, mh_agg, args.seed, out_dir)
    elapsed = time.perf_counter() - t0
    logger.info("Task 3 completed in %.1f s", elapsed)
    if elapsed > 900:
        logger.warning("Runtime budget exceeded 15 minutes (TEST G2)")


if __name__ == "__main__":
    main()

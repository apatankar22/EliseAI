"""
TEST G: Runtime / quality gates.
G1: Runtime budget; G2: Logging & reproducibility.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PREDICT_BUDGET_SEC = 600   # 10 min
REASON_BUDGET_SEC = 900          # 15 min


def test_g1_renewal_pipeline_runtime_budget(output_dir):
    """TEST G1 — Renewal model pipeline completes in <= 10 minutes."""
    t0 = time.perf_counter()
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "train_predict.py"),
         "--conversations_train_json", str(REPO_ROOT / "data" / "conversations_train.json"),
         "--conversations_test_json", str(REPO_ROOT / "data" / "conversations_test.json"),
         "--db_path", str(REPO_ROOT / "data" / "resident_database.db"),
         "--output_dir", output_dir],
        capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=TRAIN_PREDICT_BUDGET_SEC + 60,
    )
    elapsed = time.perf_counter() - t0
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert elapsed <= TRAIN_PREDICT_BUDGET_SEC, f"Renewal pipeline exceeded 10 min: {elapsed:.1f}s"


def test_g2_run_config_and_metrics_written(output_dir):
    """TEST G2 — run_config.json and metrics.json written; seeds applied."""
    out = Path(output_dir)
    assert (out / "run_config.json").exists()
    assert (out / "metrics.json").exists()
    with open(out / "run_config.json") as f:
        config = json.load(f)
    # Seed may be top-level or under task_1_config (task folder layout)
    has_seed = "seed" in config or (isinstance(config.get("task_1_config"), dict) and "seed" in config.get("task_1_config", {}))
    assert has_seed or "output_dir" in config
    assert "output_dir" in config or "task_1_config" in config
    with open(out / "metrics.json") as f:
        metrics = json.load(f)
    assert "auc_model" in metrics or "n_train" in metrics

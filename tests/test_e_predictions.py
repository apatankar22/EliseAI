"""
TEST E: Prediction CSV output.
E1: Required columns and types; E2: Stable ordering.
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data_loading


@pytest.fixture
def predictions_csv(output_dir, repo_root):
    """Run pipeline to produce predictions if not present, then read."""
    out = Path(output_dir)
    p = out / "predictions.csv"
    if not p.exists():
        subprocess.run(
            [sys.executable, str(repo_root / "train_predict.py"),
             "--conversations_train_json", str(repo_root / "data" / "conversations_train.json"),
             "--conversations_test_json", str(repo_root / "data" / "conversations_test.json"),
             "--db_path", str(repo_root / "data" / "resident_database.db"),
             "--output_dir", str(out)],
            check=True, capture_output=True, cwd=str(repo_root), timeout=120,
        )
    return pd.read_csv(p)


def test_e1_required_columns_and_types(predictions_csv, db_path):
    """TEST E1 — CSV has resident_id, unit_number, renewal_decision, probability_of_renewal."""
    required = ["resident_id", "unit_number", "renewal_decision", "probability_of_renewal"]
    for col in required:
        assert col in predictions_csv.columns, f"Missing column {col}"
    assert predictions_csv["renewal_decision"].isin([0, 1]).all()
    assert (predictions_csv["probability_of_renewal"] >= 0).all() and (predictions_csv["probability_of_renewal"] <= 1).all()
    tables = data_loading.load_db(db_path)
    n_test = len(tables["residents_test"])
    assert len(predictions_csv) == n_test
    assert set(predictions_csv["resident_id"].astype(str)) == set(tables["residents_test"]["resident_id"].astype(str))


def test_e2_stable_ordering(predictions_csv):
    """TEST E2 — Rows sorted by resident_id ascending."""
    ids = predictions_csv["resident_id"].astype(str)
    sorted_ids = sorted(ids, key=lambda x: x.zfill(10))
    assert list(ids) == sorted_ids

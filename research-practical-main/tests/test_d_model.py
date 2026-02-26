"""
TEST D: Model training & evaluation.
D1: Baseline trains; D2: Metric vs random; D3: Determinism.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data_loading, features
from task_1 import model as task1_model
from task_2 import evaluate as task2_evaluate


@pytest.fixture
def train_data(db_path, conversations_train_json, conversations_test_json):
    raw_train = data_loading.load_conversations_raw(conversations_train_json)
    raw_test = data_loading.load_conversations_raw(conversations_test_json)
    conv_train = data_loading.load_conversations_json(conversations_train_json)
    conv_test = data_loading.load_conversations_json(conversations_test_json)
    tables = data_loading.load_db(db_path)
    X_train, y_train, X_test = features.build_dataset(tables, conv_train, conv_test, raw_train, raw_test)
    return X_train, y_train.values, X_test


class TestD1_BaselineTrains:
    """TEST D1 — Baseline model trains end-to-end."""

    def test_training_finishes_produces_valid_probs(self, train_data):
        X_train, y_train, _ = train_data
        trained, p_train = task1_model.train_model(X_train, y_train, seed=42)
        assert trained is not None
        assert len(p_train) == len(y_train)
        assert np.all((p_train >= 0) & (p_train <= 1))
        assert not np.any(np.isnan(p_train))
        assert not np.any(np.isinf(p_train))


class TestD2_MetricVsRandom:
    """TEST D2 — ROC-AUC computed; random baseline; logged."""

    def test_auc_in_range_and_logged(self, train_data):
        X_train, y_train, _ = train_data
        trained, _ = task1_model.train_model(X_train, y_train, seed=42)
        metrics = task2_evaluate.evaluate_model(trained, X_train, y_train, seed=42)
        assert 0.0 <= metrics["auc_model"] <= 1.0
        assert 0.0 <= metrics["auc_random"] <= 1.0
        assert "auc_model" in metrics
        assert "auc_random" in metrics


class TestD3_Determinism:
    """TEST D3 — Same seed => same AUC and same test predictions."""

    def test_same_seed_same_outputs(self, train_data):
        X_train, y_train, X_test = train_data
        seed = 42
        m1, _ = task1_model.train_model(X_train, y_train, seed=seed)
        m2, _ = task1_model.train_model(X_train, y_train, seed=seed)
        met1 = task2_evaluate.evaluate_model(m1, X_train, y_train, seed=seed)
        met2 = task2_evaluate.evaluate_model(m2, X_train, y_train, seed=seed)
        assert abs(met1["auc_model"] - met2["auc_model"]) <= 1e-6
        p1 = task2_evaluate.predict_test(m1, X_test, threshold=0.5)
        p2 = task2_evaluate.predict_test(m2, X_test, threshold=0.5)
        pd.testing.assert_frame_equal(p1.sort_values("resident_id").reset_index(drop=True),
                                      p2.sort_values("resident_id").reset_index(drop=True))

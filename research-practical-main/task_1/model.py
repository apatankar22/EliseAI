"""Train renewal prediction model. Task 1 — Build a Renewal Prediction Model."""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.model_common import get_feature_matrix

logger = logging.getLogger(__name__)


def train_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    seed: int = 42,
) -> tuple[object, np.ndarray]:
    """Train baseline model; return model and p_train (probabilities)."""
    np.random.seed(seed)
    X = get_feature_matrix(X_train)
    y = np.asarray(y_train).ravel()
    model = LogisticRegression(random_state=seed, max_iter=2000)
    model.fit(X, y)
    p_train = model.predict_proba(X)[:, 1]
    p_train = np.clip(p_train, 0.0, 1.0)
    if np.any(np.isnan(p_train)) or np.any(np.isinf(p_train)):
        raise ValueError("Model produced NaN/inf or out-of-range probabilities")
    if len(p_train) != len(y):
        raise ValueError("Predictions length mismatch training rows")
    return model, p_train

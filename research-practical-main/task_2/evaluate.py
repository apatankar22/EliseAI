"""Model evaluation and prediction CSV. Task 2 — Model Evaluation."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.model_common import get_feature_matrix

logger = logging.getLogger(__name__)


def evaluate_model(
    model: object,
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int = 42,
) -> dict:
    """Compute ROC-AUC on validation split and random baseline; log and return metrics."""
    np.random.seed(seed)
    y = np.asarray(y).ravel()
    Xm = get_feature_matrix(X)
    _, X_va, _, y_va = train_test_split(Xm, y, test_size=0.25, random_state=seed, stratify=y)
    if len(y_va) == 0:
        return {"auc_model": 0.5, "auc_random": 0.5}
    p_va = model.predict_proba(X_va)[:, 1]
    auc_model = roc_auc_score(y_va, p_va)
    random_probs = np.random.RandomState(seed).uniform(0, 1, size=len(y_va))
    auc_random = roc_auc_score(y_va, random_probs)
    assert 0.0 <= auc_model <= 1.0
    assert 0.0 <= auc_random <= 1.0
    logger.info("auc_model=%.6f, auc_random=%.6f, auc_model - 0.5=%.6f", auc_model, auc_random, auc_model - 0.5)
    return {"auc_model": float(auc_model), "auc_random": float(auc_random)}


def predict_test(
    model: object,
    X_test: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Build predictions DataFrame: resident_id, unit_number, renewal_decision, probability_of_renewal; sorted by resident_id."""
    Xm = get_feature_matrix(X_test)
    prob = model.predict_proba(Xm)[:, 1]
    prob = np.clip(prob, 0.0, 1.0)
    df = X_test[["resident_id", "unit_number"]].copy()
    df["probability_of_renewal"] = prob
    df["renewal_decision"] = (prob >= threshold).astype(int)
    df = df.sort_values("resident_id", key=lambda s: s.astype(str).str.zfill(10))
    return df.reset_index(drop=True)


def write_predictions_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_metrics(metrics: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def write_run_config(config: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(config, f, indent=2)

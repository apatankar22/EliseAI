"""Shared feature matrix logic for Task 1 (train) and Task 2 (evaluate)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS = [
    "conv_num_turns", "conv_duration_hours", "conv_user_msg_count",
    "conv_contains_price_terms", "conv_contains_maintenance_terms",
    "mh_total_count", "mh_days_since_last", "mh_count_last_30d", "mh_count_last_90d",
    "offer_rent", "offer_term_months", "offer_is_latest",
]


def get_feature_matrix(X: pd.DataFrame) -> np.ndarray:
    """Extract numeric feature matrix; fill NaN with 0."""
    cols = [c for c in FEATURE_COLS if c in X.columns]
    out = X[cols].copy()
    out = out.fillna(0)
    return out.values.astype(np.float64)

"""
Feature engineering: maintenance, renewal offers, conversation-derived, final matrix.
Satisfies: TEST B1, B2, B3, B4.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
import numpy as np

from . import data_loading

logger = logging.getLogger(__name__)

# Price-related terms for conversation feature (TEST B3); use (?:...) to avoid capture-group warning
PRICE_TERMS = re.compile(
    r"\b(?:rent|price|rate|cost|fee|increase|expensive|afford|budget|payment|monthly)\b",
    re.IGNORECASE,
)
MAINTENANCE_TERMS = re.compile(
    r"\b(?:maintenance|repair|fix|broken|leak|work order|technician|HVAC|plumb|electrical)\b",
    re.IGNORECASE,
)


def build_maintenance_features(
    maintenance_df: pd.DataFrame,
    resident_ids: pd.Series,
    reference_dates: pd.Series,
) -> pd.DataFrame:
    """
    TEST B1: Per resident_id: mh_total_count, mh_days_since_last, mh_count_last_30d, mh_count_last_90d.
    Reference date per resident: conversation end_time if available; else lease end; else max timestamp in maintenance.
    """
    if "resident_id" not in maintenance_df.columns:
        raise ValueError("maintenance_df must have resident_id")
    mh = maintenance_df.copy()
    mh["resident_id"] = mh["resident_id"].astype(str).str.strip()

    mh["_ts"] = pd.to_datetime(mh["date_submitted"], errors="coerce")
    mh = mh.dropna(subset=["_ts"])

    rows = []
    for rid in resident_ids.unique():
        sub = mh[mh["resident_id"] == rid]
        ref_dt = reference_dates.get(rid)
        if pd.isna(ref_dt):
            ref_dt = sub["_ts"].max() if len(sub) else pd.NaT
        if pd.isna(ref_dt):
            ref_dt = pd.Timestamp.now()

        mh_total_count = len(sub)
        if mh_total_count == 0:
            mh_days_since_last = np.nan
            mh_count_last_30d = 0
            mh_count_last_90d = 0
        else:
            last_ts = sub["_ts"].max()
            mh_days_since_last = (pd.Timestamp(ref_dt) - last_ts).total_seconds() / 86400.0
            ref_dt = pd.Timestamp(ref_dt)
            mh_count_last_30d = (sub["_ts"] >= (ref_dt - pd.Timedelta(days=30))).sum()
            mh_count_last_90d = (sub["_ts"] >= (ref_dt - pd.Timedelta(days=90))).sum()

        rows.append({
            "resident_id": rid,
            "mh_total_count": int(mh_total_count),
            "mh_days_since_last": mh_days_since_last,
            "mh_count_last_30d": int(mh_count_last_30d),
            "mh_count_last_90d": int(mh_count_last_90d),
        })

    out = pd.DataFrame(rows)
    if len(out) != out["resident_id"].nunique():
        raise ValueError("Aggregation produced multiple rows per resident")
    return out


def build_offer_features(offers_df: pd.DataFrame, residents_df: pd.DataFrame) -> pd.DataFrame:
    """
    TEST B2: One row per resident_id with offer_rent, offer_term_months (if present else NaN), offer_is_latest=1.
    Primary offer per unit: most recent date_sent, then stable sort. Join to residents by unit_number = unit.
    """
    offers = offers_df.copy()
    residents = residents_df.copy()
    residents["resident_id"] = residents["resident_id"].astype(str).str.strip()

    offers["date_sent_parsed"] = pd.to_datetime(offers["date_sent"], errors="coerce")
    offers = offers.dropna(subset=["date_sent_parsed"])
    offers = offers.sort_values(
        ["unit", "date_sent_parsed", "rent", "sent_by"],
        ascending=[True, False, True, True],
    )
    primary = offers.drop_duplicates(subset=["unit"], keep="first")[["unit", "rent"]].rename(columns={"rent": "offer_rent"})
    primary["offer_term_months"] = np.nan
    primary["offer_is_latest"] = 1

    # One row per resident: merge residents with primary by unit_number = unit
    out = residents[["resident_id", "unit_number"]].merge(
        primary,
        left_on="unit_number",
        right_on="unit",
        how="left",
    ).drop(columns=["unit_number", "unit"], errors="ignore")
    out = out[["resident_id", "offer_rent", "offer_term_months", "offer_is_latest"]]
    if out["resident_id"].duplicated().any():
        raise ValueError("Multiple rows per resident after offer selection")
    return out


def build_conversation_features(conv_df: pd.DataFrame) -> pd.DataFrame:
    """
    TEST B3: Per resident_id: conv_num_turns, conv_duration_hours, conv_user_msg_count,
    conv_contains_price_terms, conv_contains_maintenance_terms.
    """
    if conv_df.empty:
        return pd.DataFrame(columns=[
            "resident_id", "conv_num_turns", "conv_duration_hours", "conv_user_msg_count",
            "conv_contains_price_terms", "conv_contains_maintenance_terms",
        ])
    df = conv_df.copy()
    df["resident_id"] = df["resident_id"].astype(str).str.strip()
    df["conv_num_turns"] = df["num_turns"].astype(int)
    df["conv_duration_hours"] = (
        (df["end_time"] - df["start_time"]).dt.total_seconds() / 3600.0
    ).astype(float)
    # We need user message count - not in current conv_df; we have full_text and num_turns. Load from raw or add in loader.
    # Spec: conv_user_msg_count (int). So we need to store it in conv_df. Add in data_loading when building full_text.
    if "conv_user_msg_count" not in df.columns:
        # Approximate from full_text if we don't have it: we don't. So we need to add user_msg_count in loader.
        df["conv_user_msg_count"] = 0  # placeholder; will set in build_dataset when we have raw conv
    df["conv_contains_price_terms"] = (df["full_text"].fillna("").str.contains(PRICE_TERMS).astype(int))
    df["conv_contains_maintenance_terms"] = (df["full_text"].fillna("").str.contains(MAINTENANCE_TERMS).astype(int))

    out = df[[
        "resident_id", "conv_num_turns", "conv_duration_hours", "conv_user_msg_count",
        "conv_contains_price_terms", "conv_contains_maintenance_terms",
    ]].copy()
    if out["resident_id"].duplicated().any():
        out = out.drop_duplicates(subset=["resident_id"], keep="first")
    return out


def add_user_msg_count_to_conv_df(conv_df: pd.DataFrame, raw_conversations: list[dict]) -> pd.DataFrame:
    """Add conv_user_msg_count to conv_df using raw conversation list (by resident_id)."""
    rid_to_count = {}
    for rec in raw_conversations:
        rid = str(rec.get("resident_id", "")).strip()
        conv = rec.get("conversation", [])
        n = sum(1 for t in conv if t.get("role") == "user")
        rid_to_count[rid] = n
    conv_df = conv_df.copy()
    conv_df["conv_user_msg_count"] = conv_df["resident_id"].map(rid_to_count).fillna(0).astype(int)
    return conv_df


def _reference_dates_series(conv_df: pd.DataFrame, residents_df: pd.DataFrame) -> pd.Series:
    """Reference date per resident: conversation end_time if available else lease_end_date."""
    residents_df = residents_df.copy()
    residents_df["resident_id"] = residents_df["resident_id"].astype(str).str.strip()
    lease_end = pd.to_datetime(residents_df["lease_end_date"], errors="coerce")
    ref = pd.Series(dict(zip(residents_df["resident_id"], lease_end)))
    if not conv_df.empty and "end_time" in conv_df.columns:
        conv_df = conv_df.copy()
        conv_df["resident_id"] = conv_df["resident_id"].astype(str).str.strip()
        conv_end = conv_df.set_index("resident_id")["end_time"]
        ref = ref.combine_first(conv_end)
    return ref


def build_dataset(
    tables: dict[str, pd.DataFrame],
    conv_train: pd.DataFrame,
    conv_test: pd.DataFrame,
    raw_train: list[dict],
    raw_test: list[dict],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    TEST B4: Join residents + maintenance + offers + conversation features.
    Returns X_train, y_train, X_test; one row per resident_id; log rows, columns, missing per column.
    """
    residents_train = tables["residents_train"].copy()
    residents_test = tables["residents_test"].copy()
    residents_train["resident_id"] = residents_train["resident_id"].astype(str).str.strip()
    residents_test["resident_id"] = residents_test["resident_id"].astype(str).str.strip()

    reference_dates_train = _reference_dates_series(conv_train, residents_train)
    reference_dates_test = _reference_dates_series(conv_test, residents_test)

    # Conversation features (with user msg count from raw)
    conv_train = add_user_msg_count_to_conv_df(conv_train, raw_train)
    conv_test = add_user_msg_count_to_conv_df(conv_test, raw_test)
    cf_train = build_conversation_features(conv_train)
    cf_test = build_conversation_features(conv_test)

    # Maintenance features
    mh_train = build_maintenance_features(
        tables["maintenance_history_train"],
        residents_train["resident_id"],
        reference_dates_train,
    )
    mh_test = build_maintenance_features(
        tables["maintenance_history_test"],
        residents_test["resident_id"],
        reference_dates_test,
    )

    # Offer features (train and test)
    off_train = build_offer_features(tables["renewal_offers_train"], residents_train)
    off_test = build_offer_features(tables["renewal_offers_test"], residents_test)

    # Merge train
    X_train = residents_train[["resident_id", "unit_number"]].copy()
    X_train = X_train.merge(cf_train, on="resident_id", how="left")
    X_train = X_train.merge(mh_train, on="resident_id", how="left")
    X_train = X_train.merge(off_train, on="resident_id", how="left")
    X_train = X_train.fillna({"mh_total_count": 0, "mh_count_last_30d": 0, "mh_count_last_90d": 0})

    # Merge test
    X_test = residents_test[["resident_id", "unit_number"]].copy()
    X_test = X_test.merge(cf_test, on="resident_id", how="left")
    X_test = X_test.merge(mh_test, on="resident_id", how="left")
    X_test = X_test.merge(off_test, on="resident_id", how="left")
    X_test = X_test.fillna({"mh_total_count": 0, "mh_count_last_30d": 0, "mh_count_last_90d": 0})

    y_train = data_loading.build_train_labels(tables)
    y_train = y_train.reindex(X_train["resident_id"]).values
    if np.isnan(y_train).any():
        raise ValueError("y_train has nulls after reindex")

    # Feature columns only for model (exclude resident_id, unit_number for training; keep for output)
    feature_cols = [c for c in X_train.columns if c not in ("resident_id", "unit_number")]
    X_train_f = X_train[feature_cols]
    X_test_f = X_test[feature_cols]

    logger.info("X_train rows=%d cols=%d", len(X_train_f), len(X_train_f.columns))
    logger.info("X_test rows=%d cols=%d", len(X_test_f), len(X_test_f.columns))
    missing = X_train_f.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False).head(10)
    if len(missing) > 0:
        logger.info("Top missing per column: %s", missing.to_dict())

    return X_train, pd.Series(y_train, index=X_train["resident_id"]), X_test

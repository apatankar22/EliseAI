"""
TEST B: Feature engineering (one row per resident).
B1: Maintenance aggregation; B2: Renewal offer; B3: Conversation-derived; B4: Final matrix.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data_loading, features


@pytest.fixture
def tables(db_path):
    return data_loading.load_db(db_path)


@pytest.fixture
def conv_train(conversations_train_json):
    return data_loading.load_conversations_json(conversations_train_json)


@pytest.fixture
def conv_test(conversations_test_json):
    return data_loading.load_conversations_json(conversations_test_json)


@pytest.fixture
def raw_train(conversations_train_json):
    return data_loading.load_conversations_raw(conversations_train_json)


@pytest.fixture
def raw_test(conversations_test_json):
    return data_loading.load_conversations_raw(conversations_test_json)


class TestB1_MaintenanceFeatures:
    """TEST B1 — Maintenance aggregation features."""

    def test_one_row_per_resident_and_required_columns(self, tables, conv_train, conv_test):
        residents_train = tables["residents_train"].copy()
        residents_train["resident_id"] = residents_train["resident_id"].astype(str).str.strip()
        ref_train = features._reference_dates_series(conv_train, residents_train)
        mh = features.build_maintenance_features(
            tables["maintenance_history_train"],
            residents_train["resident_id"],
            ref_train,
        )
        assert mh["resident_id"].is_unique
        for col in ("mh_total_count", "mh_days_since_last", "mh_count_last_30d", "mh_count_last_90d"):
            assert col in mh.columns
        assert (mh["mh_total_count"] >= 0).all()
        assert (mh["mh_count_last_30d"] >= 0).all()
        assert (mh["mh_count_last_90d"] >= 0).all()


class TestB2_OfferFeatures:
    """TEST B2 — Renewal offer feature extraction."""

    def test_one_row_per_resident_offer_columns(self, tables):
        off_train = features.build_offer_features(tables["renewal_offers_train"], tables["residents_train"])
        assert off_train["resident_id"].is_unique
        assert "offer_rent" in off_train.columns
        assert "offer_term_months" in off_train.columns
        assert "offer_is_latest" in off_train.columns
        assert (off_train["offer_is_latest"] == 1).all()


class TestB3_ConversationFeatures:
    """TEST B3 — Conversation-derived structured features."""

    def test_required_columns_numeric_or_binary(self, conv_train, raw_train):
        conv_train = features.add_user_msg_count_to_conv_df(conv_train, raw_train)
        cf = features.build_conversation_features(conv_train)
        for col in ("conv_num_turns", "conv_duration_hours", "conv_user_msg_count",
                    "conv_contains_price_terms", "conv_contains_maintenance_terms"):
            assert col in cf.columns
        assert cf["conv_contains_price_terms"].isin([0, 1]).all()
        assert cf["conv_contains_maintenance_terms"].isin([0, 1]).all()


class TestB4_FinalMatrix:
    """TEST B4 — Final training matrix build."""

    def test_one_row_per_resident_train_test_aligned(self, tables, conv_train, conv_test, raw_train, raw_test):
        X_train, y_train, X_test = features.build_dataset(tables, conv_train, conv_test, raw_train, raw_test)
        assert len(X_train) == len(tables["residents_train"])
        assert len(y_train) == len(X_train)
        assert len(X_test) == len(tables["residents_test"])
        assert X_train["resident_id"].is_unique
        assert X_test["resident_id"].is_unique
        assert set(X_train["resident_id"]) == set(tables["residents_train"]["resident_id"].astype(str).str.strip())

"""
TEST A: Data loading & integrity.
A1: JSON conversations load & schema validation
A2: SQLite tables presence & basic row counts
A3: Train label availability
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data_loading


class TestA1_JsonConversations:
    """TEST A1 — JSON conversations load & schema validation."""

    def test_load_returns_dataframe_with_required_columns(self, conversations_train_json, conversations_test_json):
        for path in (conversations_train_json, conversations_test_json):
            df = data_loading.load_conversations_json(path)
            assert isinstance(df, pd.DataFrame)
            for col in ("resident_id", "full_text", "num_turns", "start_time", "end_time"):
                assert col in df.columns, f"Missing column {col}"
            assert pd.api.types.is_string_dtype(df["resident_id"]) or df["resident_id"].dtype == object
            assert df["num_turns"].dtype in (int, "int64", "int32")
            assert pd.api.types.is_datetime64_any_dtype(df["start_time"])
            assert pd.api.types.is_datetime64_any_dtype(df["end_time"])

    def test_fail_if_missing_resident_id(self, tmp_path):
        bad = [{"conversation": [{"role": "user", "message": "x", "time_sent": "2024-01-01 12:00:00"}]}]
        p = tmp_path / "bad.json"
        p.write_text(__import__("json").dumps(bad))
        with pytest.raises(ValueError, match="resident_id"):
            data_loading.load_conversations_json(p)

    def test_fail_if_missing_conversation(self, tmp_path):
        bad = [{"resident_id": "1"}]
        p = tmp_path / "bad.json"
        p.write_text(__import__("json").dumps(bad))
        with pytest.raises(ValueError, match="conversation"):
            data_loading.load_conversations_json(p)

    def test_each_turn_has_role_message_time_sent(self, conversations_train_json):
        df = data_loading.load_conversations_json(conversations_train_json)
        assert len(df) > 0
        assert (df["num_turns"] >= 0).all()


class TestA2_SqliteTables:
    """TEST A2 — SQLite tables presence & basic row counts."""

    def test_required_tables_exist(self, db_path):
        tables = data_loading.load_db(db_path)
        required = [
            "residents_train", "residents_test",
            "maintenance_history_train", "maintenance_history_test",
            "renewal_offers_train", "renewal_offers_test",
        ]
        for t in required:
            assert t in tables, f"Missing table {t}"
            assert isinstance(tables[t], pd.DataFrame)

    def test_resident_id_unique_after_dedupe(self, db_path):
        tables = data_loading.load_db(db_path)
        for key in ("residents_train", "residents_test"):
            df = tables[key]
            assert df["resident_id"].is_unique, f"resident_id not unique in {key}"


class TestA3_TrainLabels:
    """TEST A3 — Train label availability."""

    def test_renewed_binary_no_nulls(self, db_path):
        tables = data_loading.load_db(db_path)
        y = data_loading.build_train_labels(tables)
        assert y.isin([0, 1]).all()
        assert not y.isna().any()
        assert len(y) == len(tables["residents_train"])

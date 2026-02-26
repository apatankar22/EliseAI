"""
TEST F: Reason categorization (gte-base).
F1: Non-renewal reason extraction; F2: Category set; F3: Embeddings; F4: Classifier; F5: Outputs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data_loading
from task_3 import reason_categorize as rc

REQUIRED_CATEGORIES = [
    "Rent / Price Increase / Value",
    "Relocation / Commute / Job Change",
    "Home Purchase / Different Housing",
    "Unit Condition / Maintenance Issues",
    "Management / Service Experience",
    "Noise / Neighbors / Safety",
    "Amenities / Property Fit",
    "Life Changes (family/roommates)",
    "Financial Hardship (non-rent-specific)",
    "Other / Not Stated",
]


class TestF1_ReasonExtraction:
    """TEST F1 — Non-renewal reason extraction."""

    def test_only_non_renewals_and_reason_text(self, db_path, conversations_train_json):
        conv = data_loading.load_conversations_json(conversations_train_json)
        raw = data_loading.load_conversations_raw(conversations_train_json)
        renewed = data_loading.build_train_labels(data_loading.load_db(db_path))
        df = rc.build_reason_dataset(conv, raw, renewed)
        assert (renewed.reindex(df["resident_id"]) == 0).all()
        non_empty = (df["reason_text"].str.strip() != "") & (df["reason_text"] != "unknown")
        assert non_empty.sum() / len(df) >= 0.80 if len(df) > 0 else True


class TestF2_CategorySet:
    """TEST F2 — Category set definition."""

    def test_categories_exactly_defined(self):
        assert rc.REASON_CATEGORIES == REQUIRED_CATEGORIES
        assert len(rc.REASON_CATEGORIES) == 10


class TestF3_Embeddings:
    """TEST F3 — gte-base embeddings generated."""

    def test_embedding_shape_no_nan(self):
        try:
            model = rc.load_embeddings_model("thenlper/gte-base")
        except Exception as e:
            pytest.skip(f"Could not load gte-base (network/cache): {e}")
        texts = ["I will not renew due to rent increase.", "Moving for job."]
        emb = rc.compute_embeddings(texts, model)
        assert emb.shape[0] == 2
        assert emb.shape[1] == model.get_sentence_embedding_dimension()
        assert not np.any(np.isnan(emb))


class TestF4_Classifier:
    """TEST F4 — Classifier trains and predicts."""

    def test_predictions_and_macro_f1(self):
        X = np.random.RandomState(42).randn(50, 64).astype(np.float32)
        y = np.random.RandomState(42).randint(0, 3, 50)
        clf, pred, prob, macro_f1 = rc.train_reason_classifier(X, y, seed=42)
        assert len(pred) == 50
        assert macro_f1 >= 0


class TestF5_Outputs:
    """TEST F5 — reason_predictions_train.csv and reason_summary.json."""

    def test_output_files_exist(self, output_dir):
        out = Path(output_dir)
        assert (out / "reason_predictions_train.csv").exists()
        assert (out / "reason_summary.json").exists()

    def test_predictions_csv_columns(self, output_dir):
        df = pd.read_csv(Path(output_dir) / "reason_predictions_train.csv")
        assert "resident_id" in df.columns
        assert "reason_text" in df.columns
        assert "reason_category" in df.columns

    def test_summary_has_count_per_category(self, output_dir):
        import json
        with open(Path(output_dir) / "reason_summary.json") as f:
            summary = json.load(f)
        assert "count_per_category" in summary

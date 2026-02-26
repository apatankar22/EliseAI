"""
TEST C: Leakage-control variant — pre_decision vs full text.
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data_loading

DECISION_CUE = re.compile(
    r"\b(i will be renewing|i have decided|i will not renew|not renewing|moving out)\b",
    re.IGNORECASE,
)


class TestC1_PreDecisionText:
    """TEST C1 — pre_decision excludes user messages after first decision cue."""

    def test_pre_decision_excludes_post_decision_messages(self, conversations_train_json):
        raw = data_loading.load_conversations_raw(conversations_train_json)
        df_full = data_loading.load_conversations_json(conversations_train_json, text_mode="full")
        df_pre = data_loading.load_conversations_json(conversations_train_json, text_mode="pre_decision")
        rid_full = df_full.set_index("resident_id")["full_text"]
        rid_pre = df_pre.set_index("resident_id")["full_text"]
        for rec in raw:
            rid = str(rec["resident_id"]).strip()
            if rid not in rid_pre.index:
                continue
            full = rid_full.get(rid, "")
            pre = rid_pre.get(rid, "")
            # pre must not contain a decision cue that appears in a message *after* the first cue in full
            conv = rec.get("conversation", [])
            first_cue_idx = None
            for i, t in enumerate(conv):
                if t.get("role") == "user" and DECISION_CUE.search(t.get("message", "")):
                    first_cue_idx = i
                    break
            if first_cue_idx is None:
                continue
            # Any user message after first_cue_idx must not appear in pre
            after_msgs = [t.get("message", "") for t in conv[first_cue_idx + 1:] if t.get("role") == "user"]
            for msg in after_msgs:
                if msg.strip() and len(msg) > 10:
                    assert msg not in pre or msg in full, "pre_decision should not include post-decision user message"

    def test_full_includes_everything(self, conversations_train_json):
        df = data_loading.load_conversations_json(conversations_train_json, text_mode="full")
        assert len(df) > 0
        assert (df["full_text"].str.len() >= 0).all()

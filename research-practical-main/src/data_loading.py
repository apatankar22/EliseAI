"""
Data loading and integrity: JSON conversations, SQLite DB, train labels.
Satisfies: TEST A1, A2, A3.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Decision cues for pre_decision text truncation (TEST C1)
DECISION_CUE_PATTERN = re.compile(
    r"\b(i will be renewing|i have decided|i will not renew|not renewing|moving out)\b",
    re.IGNORECASE,
)

# Required DB tables (TEST A2)
REQUIRED_TABLES = [
    "residents_train",
    "residents_test",
    "maintenance_history_train",
    "maintenance_history_test",
    "renewal_offers_train",
    "renewal_offers_test",
]

# Datetime formats to try for time_sent
DATETIME_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
]


def parse_time_sent(ts: str) -> datetime | None:
    """Parse time_sent string; return None if unparseable."""
    if not ts or not isinstance(ts, str):
        return None
    ts = ts.strip()
    for fmt in DATETIME_FORMATS:
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    return None


def load_conversations_raw(path: str | Path) -> list[dict]:
    """Load raw list of conversation objects from JSON."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_conversations_json(path: str | Path, text_mode: str = "full") -> pd.DataFrame:
    """
    Load conversations JSON and return DataFrame with resident_id, full_text, num_turns, start_time, end_time.
    TEST A1: schema validation; fail if missing resident_id/conversation; allow <=1% unparseable time_sent (log and drop).
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list):
        raise ValueError("conversations JSON must be a list of objects")

    rows = []
    bad_time_count = 0
    for i, rec in enumerate(raw):
        if not isinstance(rec, dict):
            raise ValueError(f"Record {i}: expected object, got {type(rec)}")
        if "resident_id" not in rec:
            raise ValueError(f"Record {i}: missing 'resident_id'")
        if "conversation" not in rec:
            raise ValueError(f"Record {i}: missing 'conversation'")

        conv = rec["conversation"]
        if not isinstance(conv, list):
            raise ValueError(f"Record {i}: 'conversation' must be a list")

        times = []
        messages_by_role = []
        for j, item in enumerate(conv):
            if not isinstance(item, dict):
                raise ValueError(f"Record {i} turn {j}: expected object")
            for key in ("role", "message", "time_sent"):
                if key not in item:
                    raise ValueError(f"Record {i} turn {j}: missing '{key}'")
            role = item["role"]
            msg = item["message"]
            ts = item["time_sent"]
            dt = parse_time_sent(ts)
            if dt is None:
                bad_time_count += 1
                continue
            times.append(dt)
            messages_by_role.append((role, msg))

        if not times:
            # entire conversation had no parseable times - drop row (counts toward bad %)
            continue

        start_time = min(times)
        end_time = max(times)
        num_turns = len(conv)
        full_text = get_full_text_with_mode(rec, text_mode) if text_mode == "pre_decision" else " ".join(m for _, m in messages_by_role)

        rows.append({
            "resident_id": str(rec["resident_id"]).strip(),
            "full_text": full_text,
            "num_turns": num_turns,
            "start_time": start_time,
            "end_time": end_time,
        })

    df = pd.DataFrame(rows)
    total = len(raw)
    if total > 0 and (bad_time_count / total) > 0.01:
        raise ValueError(
            f"More than 1% of records have unparseable time_sent: {bad_time_count}/{total} ({100*bad_time_count/total:.2f}%)"
        )
    if bad_time_count > 0:
        logger.warning("Dropped %d turn(s) with unparseable time_sent (%.2f%% of records)", bad_time_count, 100 * bad_time_count / total if total else 0)
    return df


def get_full_text_with_mode(rec: dict, text_mode: str) -> str:
    """
    Get full_text for one record. If text_mode=='pre_decision', exclude user messages
    after the first decision cue. TEST C1.
    """
    conv = rec.get("conversation", [])
    if text_mode != "pre_decision":
        return " ".join(item.get("message", "") for item in conv)

    parts = []
    for item in conv:
        role = item.get("role", "")
        msg = item.get("message", "")
        if role == "user" and DECISION_CUE_PATTERN.search(msg):
            parts.append(msg)
            break
        parts.append(msg)
    return " ".join(parts)


def load_db(db_path: str | Path) -> dict[str, pd.DataFrame]:
    """
    Load SQLite DB; confirm required tables exist; load residents_train/test; dedupe by resident_id.
    TEST A2.
    """
    import sqlite3

    db_path = Path(db_path)
    conn = sqlite3.connect(db_path)

    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )
    existing = {row[0] for row in cursor.fetchall()}

    missing = [t for t in REQUIRED_TABLES if t not in existing]
    if missing:
        conn.close()
        raise ValueError(f"Missing required tables: {missing}")

    result = {}
    for table in [
        "residents_train", "residents_test",
        "maintenance_history_train", "maintenance_history_test",
        "renewal_offers_train", "renewal_offers_test",
    ]:
        result[table] = pd.read_sql_query(f'SELECT * FROM "{table}"', conn)

    conn.close()

    for key in ("residents_train", "residents_test"):
        df = result[key].copy()
        df["resident_id"] = df["resident_id"].astype(str).str.strip()
        df = df.drop_duplicates(subset=["resident_id"], keep="first")
        if df["resident_id"].duplicated().any():
            raise ValueError(f"After dedupe, resident_id still non-unique in {key}")
        result[key] = df

    return result


def build_train_labels(tables: dict[str, pd.DataFrame]) -> pd.Series:
    """
    Produce binary label 'renewed' for residents_train from renewal_offers_train.
    TEST A3: renewed in {0,1}, no nulls; log class balance.
    """
    residents = tables["residents_train"].copy()
    offers = tables["renewal_offers_train"].copy()

    # Join by unit_number = unit; select primary offer per resident (most recent date_sent, then stable sort)
    offers = offers.copy()
    offers["date_sent_parsed"] = pd.to_datetime(offers["date_sent"], errors="coerce")
    offers = offers.dropna(subset=["date_sent_parsed"])
    offers = offers.sort_values(
        ["unit", "date_sent_parsed", "rent", "sent_by"],
        ascending=[True, False, True, True],
    )
    primary_offer = offers.drop_duplicates(subset=["unit"], keep="first")

    residents = residents.merge(
        primary_offer[["unit", "renewal_decision"]],
        left_on="unit_number",
        right_on="unit",
        how="left",
    )
    renewed = residents["renewal_decision"].fillna(-1)
    renewed = (renewed == 1).astype(int)
    renewed.index = residents["resident_id"]

    if renewed.isna().any():
        raise ValueError("Label contains nulls")
    if set(renewed.unique()) - {0, 1}:
        raise ValueError("Label contains non-binary values")

    counts = renewed.value_counts()
    pct = counts / len(renewed) * 100
    logger.info(
        "Class balance: renewed=0 %d (%.2f%%), renewed=1 %d (%.2f%%)",
        counts.get(0, 0), pct.get(0, 0), counts.get(1, 0), pct.get(1, 0),
    )
    return renewed

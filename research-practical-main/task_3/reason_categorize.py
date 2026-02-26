"""
Reason categorization: extract non-renewal reasons, gte-base embeddings, classifier, outputs.
Task 3 — Reason Categorization. Satisfies TEST F1–F5.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

REASON_CATEGORIES = [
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

REASON_CUE_WORDS = re.compile(
    r"\b(because|due to|moving|expensive|maintenance|noise|reason|decided|cannot|can't|won't|will not|not renewing|relocat|job|purchas|buying|condition|management|service|neighbor|safety|amenit|family|roommate|financial|hardship|afford)\b",
    re.IGNORECASE,
)


def build_reason_dataset(
    conv_df: pd.DataFrame,
    raw_conversations: list[dict],
    renewed: pd.Series,
) -> pd.DataFrame:
    renewed = renewed.reindex(conv_df["resident_id"])
    non_renewed_ids = set(renewed[renewed == 0].dropna().index.astype(str))
    if len(non_renewed_ids) == 0:
        return pd.DataFrame(columns=["resident_id", "reason_text"])

    rid_to_text = {}
    for rec in raw_conversations:
        rid = str(rec.get("resident_id", "")).strip()
        if rid not in non_renewed_ids:
            continue
        conv = rec.get("conversation", [])
        user_msgs = [(i, t.get("message", "")) for i, t in enumerate(conv) if t.get("role") == "user"]
        cued = [m for _, m in user_msgs if REASON_CUE_WORDS.search(m)]
        if cued:
            reason_text = " ".join(cued[-3:]) if len(cued) > 3 else " ".join(cued)
        else:
            reason_text = " ".join(m for _, m in user_msgs[-3:]) if user_msgs else ""
        if not reason_text or not reason_text.strip():
            reason_text = "unknown"
        rid_to_text[rid] = reason_text.strip()

    rows = [{"resident_id": rid, "reason_text": rid_to_text.get(rid, "unknown")} for rid in non_renewed_ids]
    df = pd.DataFrame(rows)
    non_empty = (df["reason_text"] != "").sum() + (df["reason_text"] != "unknown").sum()
    if len(df) > 0 and (non_empty / len(df)) < 0.80:
        logger.warning("reason_text non-empty for %.1f%% of non-renewals (target >=80%%)", 100 * non_empty / len(df))
    return df


def load_embeddings_model(model_name: str = "thenlper/gte-base"):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError("sentence_transformers required for reason categorization; pip install sentence-transformers")
    model = SentenceTransformer(model_name)
    return model


def compute_embeddings(reason_texts: list[str], model) -> np.ndarray:
    arr = model.encode(reason_texts, show_progress_bar=False)
    arr = np.asarray(arr, dtype=np.float64)
    if np.any(np.isnan(arr)):
        raise ValueError("Embeddings contain NaN")
    return arr


def train_reason_classifier(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
) -> tuple[object, np.ndarray, np.ndarray, float]:
    np.random.seed(seed)
    if len(np.unique(y)) < 2:
        pred = np.full(len(y), y[0] if len(y) else 0)
        return None, pred, np.zeros((len(y), len(REASON_CATEGORIES))), 0.0

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    clf = LogisticRegression(random_state=seed, max_iter=500)
    clf.fit(X_tr, y_tr)
    pred_va = clf.predict(X_va)
    macro_f1 = f1_score(y_va, pred_va, average="macro", zero_division=0)
    logger.info("Reason classifier Macro F1 (val)=%.4f", macro_f1)
    clf.fit(X, y)
    pred_all = clf.predict(X)
    try:
        prob_all = clf.predict_proba(X)
    except Exception:
        prob_all = np.zeros((len(X), len(REASON_CATEGORIES)))
    return clf, pred_all, prob_all, macro_f1


def keyword_to_category(reason_text: str) -> int:
    text = (reason_text or "").lower()
    if not text or text == "unknown":
        return 9
    if re.search(r"\b(rent|price|increase|expensive|rate|afford|value)\b", text):
        return 0
    if re.search(r"\b(relocat|commute|job|move.*(out|state|city))\b", text):
        return 1
    if re.search(r"\b(purchas|buying|house|different housing)\b", text):
        return 2
    if re.search(r"\b(maintenance|repair|condition|broken|leak|work order)\b", text):
        return 3
    if re.search(r"\b(management|service|experience)\b", text):
        return 4
    if re.search(r"\b(noise|neighbor|safety)\b", text):
        return 5
    if re.search(r"\b(amenit|property|fit)\b", text):
        return 6
    if re.search(r"\b(family|roommate|life change)\b", text):
        return 7
    if re.search(r"\b(financial|hardship|afford)\b", text) and not re.search(r"\b(rent|price)\b", text):
        return 8
    return 9


def top_keywords_per_category(df: pd.DataFrame, category_col: str = "reason_category", text_col: str = "reason_text", top_n: int = 20) -> dict:
    vectorizer = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2))
    out = {}
    for cat in REASON_CATEGORIES:
        subset = df[df[category_col] == cat][text_col].fillna("")
        if len(subset) == 0:
            out[cat] = []
            continue
        try:
            X = vectorizer.fit_transform(subset)
            names = vectorizer.get_feature_names_out()
            scores = np.asarray(X.sum(axis=0)).ravel()
            idx = np.argsort(-scores)[:top_n]
            out[cat] = [names[i] for i in idx]
        except Exception:
            out[cat] = []
    return out


def run_reason_pipeline(
    reason_df: pd.DataFrame,
    embeddings: np.ndarray,
    mh_aggregates: pd.DataFrame | None,
    seed: int,
    output_dir: Path,
) -> None:
    y = np.array([keyword_to_category(t) for t in reason_df["reason_text"]])
    clf, pred, prob, macro_f1 = train_reason_classifier(embeddings, y, seed=seed)
    reason_df = reason_df.copy()
    reason_df["reason_category"] = [REASON_CATEGORIES[i] for i in pred]
    if prob is not None and prob.size > 0 and prob.shape[1] == len(REASON_CATEGORIES):
        reason_df["reason_category_probability"] = prob.max(axis=1)
    else:
        reason_df["reason_category_probability"] = np.nan
    out_path = output_dir / "reason_predictions_train.csv"
    reason_df.to_csv(out_path, index=False)
    counts = reason_df["reason_category"].value_counts().to_dict()
    keywords = top_keywords_per_category(reason_df, "reason_category", "reason_text", 20)
    summary = {
        "count_per_category": counts,
        "top_20_keywords_per_category": keywords,
        "macro_f1_val": macro_f1,
    }
    if mh_aggregates is not None and "mh_count_last_90d" in mh_aggregates.columns:
        merged = reason_df.merge(mh_aggregates[["resident_id", "mh_count_last_90d"]], on="resident_id", how="left")
        corr = merged.groupby("reason_category")["mh_count_last_90d"].mean().to_dict()
        summary["avg_mh_count_last_90d_by_reason_category"] = corr
    with open(output_dir / "reason_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote %s and reason_summary.json", out_path)

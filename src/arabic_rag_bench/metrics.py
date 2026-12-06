"""Reference-free and reference-based metrics with explicit limitations.

No metric here is a factuality or clinical safety verifier. Token overlap is
only a cheap lexical proxy for answer consistency with a reference answer.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

_ARABIC_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u0640]")
_TOKEN = re.compile(r"[\u0621-\u064a]+|[a-z0-9]+", re.IGNORECASE)


def normalize(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = unicodedata.normalize("NFKC", text).lower()
    text = _ARABIC_DIACRITICS.sub("", text)
    return text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"}))


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(normalize(text))


def retrieval_recall(retrieved_ids: list[str], relevant_ids: frozenset[str], k: int) -> float:
    """Recall@k, with no relevant documents defined as 1.0."""
    if k < 1:
        raise ValueError("k must be positive")
    if not relevant_ids:
        return 1.0
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)


def citation_precision(cited_ids: frozenset[str], relevant_ids: frozenset[str]) -> float:
    """Precision of declared citations relative to labeled relevant documents."""
    if not cited_ids:
        return 1.0 if not relevant_ids else 0.0
    return len(cited_ids & relevant_ids) / len(cited_ids)


def citation_recall(cited_ids: frozenset[str], relevant_ids: frozenset[str]) -> float:
    if not relevant_ids:
        return 1.0
    return len(cited_ids & relevant_ids) / len(relevant_ids)


def overlap_f1(prediction: str, reference: str) -> float:
    """Unigram token F1; equals 1.0 when no reference is provided.

    This metric is not suitable for inferring semantic equivalence.
    """
    if not reference.strip():
        return 1.0
    predicted, expected = Counter(tokens(prediction)), Counter(tokens(reference))
    if not predicted or not expected:
        return 0.0
    shared = sum((predicted & expected).values())
    precision = shared / sum(predicted.values())
    recall = shared / sum(expected.values())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

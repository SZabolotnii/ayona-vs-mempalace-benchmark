"""
BM25 enhancements: temporal date parsing and keyword overlap boosting.

These are test-only modifications to evaluate potential improvements
before integrating into production code.
"""
import re
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from bm25 import tokenize


# ── Temporal Date Parsing ──────────────────────────────────────────────

RELATIVE_DATE_PATTERNS = [
    # "N days/weeks/months ago"
    (r"(\d+)\s+days?\s+ago", "days"),
    (r"(\d+)\s+weeks?\s+ago", "weeks"),
    (r"(\d+)\s+months?\s+ago", "months"),
    # "last week/month/Tuesday/..."
    (r"last\s+week", "last_week"),
    (r"last\s+month", "last_month"),
    (r"last\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", "last_weekday"),
    # "past N days/weeks/months"
    (r"past\s+(\d+)\s+days?", "days"),
    (r"past\s+(\d+)\s+weeks?", "weeks"),
    (r"past\s+(\d+)\s+months?", "months"),
    (r"past\s+week", "last_week"),
    (r"past\s+month", "last_month"),
    # "two/three weeks ago" (word numbers)
    (r"two\s+weeks?\s+ago", "two_weeks"),
    (r"three\s+weeks?\s+ago", "three_weeks"),
    (r"two\s+months?\s+ago", "two_months"),
    (r"a\s+week\s+ago", "one_week"),
    (r"a\s+month\s+ago", "one_month"),
    # "yesterday", "recently"
    (r"\byesterday\b", "yesterday"),
    (r"\brecently\b", "recently"),
]

WEEKDAY_MAP = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def parse_temporal_range(
    query: str, question_date: str
) -> Optional[Tuple[datetime, datetime]]:
    """Parse temporal references in query relative to question_date.

    Returns (start, end) datetime range, or None if no temporal reference found.
    question_date format: "2023/07/01 (Sat) 20:43"
    """
    try:
        ref_date = datetime.strptime(question_date.split(" (")[0], "%Y/%m/%d")
    except (ValueError, IndexError):
        return None

    query_lower = query.lower()

    for pattern, kind in RELATIVE_DATE_PATTERNS:
        match = re.search(pattern, query_lower)
        if not match:
            continue

        if kind == "days":
            n = int(match.group(1))
            return (ref_date - timedelta(days=n + 3), ref_date - timedelta(days=max(0, n - 3)))
        elif kind == "weeks":
            n = int(match.group(1))
            center = ref_date - timedelta(weeks=n)
            return (center - timedelta(days=5), center + timedelta(days=5))
        elif kind == "months":
            n = int(match.group(1))
            center = ref_date - timedelta(days=30 * n)
            return (center - timedelta(days=15), center + timedelta(days=15))
        elif kind == "last_week":
            return (ref_date - timedelta(days=14), ref_date - timedelta(days=1))
        elif kind == "last_month":
            return (ref_date - timedelta(days=60), ref_date - timedelta(days=1))
        elif kind == "last_weekday":
            weekday_name = match.group(1)
            target_wd = WEEKDAY_MAP.get(weekday_name, 0)
            days_back = (ref_date.weekday() - target_wd) % 7
            if days_back == 0:
                days_back = 7
            target = ref_date - timedelta(days=days_back)
            return (target - timedelta(days=2), target + timedelta(days=2))
        elif kind == "two_weeks":
            center = ref_date - timedelta(weeks=2)
            return (center - timedelta(days=5), center + timedelta(days=5))
        elif kind == "three_weeks":
            center = ref_date - timedelta(weeks=3)
            return (center - timedelta(days=5), center + timedelta(days=5))
        elif kind == "two_months":
            center = ref_date - timedelta(days=60)
            return (center - timedelta(days=15), center + timedelta(days=15))
        elif kind == "one_week":
            center = ref_date - timedelta(weeks=1)
            return (center - timedelta(days=3), center + timedelta(days=3))
        elif kind == "one_month":
            center = ref_date - timedelta(days=30)
            return (center - timedelta(days=10), center + timedelta(days=10))
        elif kind == "yesterday":
            return (ref_date - timedelta(days=2), ref_date)
        elif kind == "recently":
            return (ref_date - timedelta(days=14), ref_date)

    return None


def parse_session_date(date_str: str) -> Optional[datetime]:
    """Parse session date: '2023/06/17 (Sat) 11:09'"""
    try:
        return datetime.strptime(date_str.split(" (")[0], "%Y/%m/%d")
    except (ValueError, IndexError):
        return None


def temporal_boost_scores(
    bm25_scores: List[Tuple[float, int]],
    session_dates: List[str],
    temporal_range: Tuple[datetime, datetime],
    boost_factor: float = 0.40,
) -> List[Tuple[float, int]]:
    """Boost BM25 scores for sessions within the temporal range.

    boost_factor: maximum boost (0.40 = 40% score increase for perfect match).
    """
    start, end = temporal_range
    boosted = []
    for score, idx in bm25_scores:
        session_dt = parse_session_date(session_dates[idx]) if idx < len(session_dates) else None
        if session_dt and start <= session_dt <= end:
            score *= (1.0 + boost_factor)
        boosted.append((score, idx))
    boosted.sort(key=lambda x: -x[0])
    return boosted


# ── Keyword Overlap Boosting ──────────────────────────────────────────

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "i", "me", "my",
    "you", "your", "we", "our", "they", "them", "their", "he", "she",
    "it", "its", "this", "that", "these", "those", "what", "which",
    "who", "whom", "when", "where", "how", "why", "not", "no", "nor",
    "and", "or", "but", "if", "then", "than", "too", "very", "just",
    "about", "above", "after", "again", "all", "also", "am", "any",
    "because", "before", "between", "both", "by", "come", "during",
    "each", "for", "from", "get", "got", "here", "in", "into", "of",
    "on", "only", "other", "out", "over", "own", "same", "so", "some",
    "such", "to", "under", "up", "with", "there", "more", "most",
}


def keyword_overlap(query_tokens: List[str], doc_tokens: List[str]) -> float:
    """Compute keyword overlap between query and document (excluding stop words)."""
    q_kw = set(query_tokens) - STOP_WORDS
    d_kw = set(doc_tokens) - STOP_WORDS
    if not q_kw:
        return 0.0
    return len(q_kw & d_kw) / len(q_kw)


def keyword_boost_scores(
    bm25_scores: List[Tuple[float, int]],
    query: str,
    corpus_texts: List[str],
    boost_weight: float = 0.30,
) -> List[Tuple[float, int]]:
    """Boost BM25 scores by keyword overlap.

    Formula (adapted from MemPalace hybrid_v4):
      boosted_score = score * (1 + boost_weight * overlap)
    """
    q_tokens = tokenize(query)
    boosted = []
    for score, idx in bm25_scores:
        d_tokens = tokenize(corpus_texts[idx]) if idx < len(corpus_texts) else []
        overlap = keyword_overlap(q_tokens, d_tokens)
        boosted_score = score * (1.0 + boost_weight * overlap)
        boosted.append((boosted_score, idx))
    boosted.sort(key=lambda x: -x[0])
    return boosted

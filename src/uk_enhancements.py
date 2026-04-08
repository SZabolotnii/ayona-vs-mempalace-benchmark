"""
Ukrainian-specific BM25 enhancements: temporal date parsing and keyword overlap boosting.

Drop-in Ukrainian counterpart to enhancements.py.
Imported conditionally by lme_adapter.py when --language uk is set.

Requires pymorphy3 for lemmatization (optional, Python 3.11+ compatible):
  pip install pymorphy3 pymorphy3-dicts-uk
"""
import re
from datetime import datetime, timedelta
from typing import Callable, List, Optional, Tuple


# ── Tokenization ──────────────────────────────────────────────────────────────

def tokenize_uk(text: str) -> List[str]:
    """Basic Ukrainian tokenizer — same regex as English, Cyrillic-compatible."""
    return re.findall(r"\w+", text.lower())


def make_lemmatizer() -> Callable[[str], List[str]]:
    """Return a Ukrainian lemmatizer using pymorphy3 (Python 3.11+ compatible).

    Requires: pip install pymorphy3 pymorphy3-dicts-uk
    Falls back to basic tokenizer if pymorphy3 is not installed.
    """
    try:
        import pymorphy3
        morph = pymorphy3.MorphAnalyzer(lang="uk")

        def lemmatize(text: str) -> List[str]:
            tokens = re.findall(r"\w+", text.lower())
            return [morph.parse(t)[0].normal_form for t in tokens]

        return lemmatize
    except ImportError:
        print(
            "WARNING: pymorphy3 not installed — falling back to basic tokenizer.\n"
            "  Install with: pip install pymorphy3 pymorphy3-dicts-uk"
        )
        return tokenize_uk


# ── Ukrainian Stop Words ───────────────────────────────────────────────────────

STOP_WORDS_UK = {
    # Conjunctions
    "і", "й", "та", "або", "чи", "але", "проте", "однак", "зате", "бо",
    "тому", "щоб", "хоча", "якщо", "коли", "поки", "доки", "як", "ніж",
    # Particles
    "не", "ні", "ані", "же", "ж", "би", "б", "лише", "тільки", "навіть",
    "саме", "якраз", "мабуть", "мовляв", "ось", "он", "от", "ну", "ну",
    # Pronouns
    "я", "ти", "він", "вона", "воно", "ми", "ви", "вони",
    "мене", "тебе", "його", "її", "нас", "вас", "їх", "їм",
    "мені", "тобі", "йому", "їй", "нам", "вам",
    "мною", "тобою", "ним", "нею", "нами", "вами", "ними",
    "мій", "твій", "його", "її", "наш", "ваш", "їх", "їхній",
    "моя", "твоя", "наша", "ваша", "моє", "твоє", "наше", "ваше",
    "себе", "собі", "собою", "свій", "своя", "своє", "свої",
    "цей", "ця", "це", "ці", "той", "та", "те", "ті",
    "такий", "така", "таке", "такі",
    "який", "яка", "яке", "які", "котрий", "котра", "котре",
    "хто", "що", "чого", "чому", "чим", "де", "куди", "звідки",
    "інший", "інша", "інше", "інші", "сам", "сама", "саме", "самі",
    "кожний", "кожна", "кожне", "кожні", "будь", "будь-який",
    # Prepositions
    "в", "у", "на", "з", "зі", "із", "до", "від", "по", "за",
    "при", "під", "над", "між", "через", "для", "про", "без",
    "після", "перед", "біля", "коло", "навколо", "серед", "крізь",
    "замість", "замість", "всупереч", "щодо", "стосовно", "відносно",
    "уздовж", "вздовж", "поза", "понад", "поміж", "посеред",
    # Auxiliaries and copulas
    "є", "був", "була", "було", "були", "буде", "будуть",
    "бути", "стати", "ставати",
    "має", "мати", "мав", "мала", "мало", "мали",
    "можна", "треба", "потрібно", "слід", "варто",
    # Common adverbs
    "дуже", "досить", "ще", "вже", "знову", "тут", "там",
    "зараз", "тоді", "потім", "спочатку", "нарешті", "взагалі",
    "взагалі", "також", "теж", "завжди", "ніколи", "часто", "рідко",
    "багато", "мало", "трохи", "майже", "приблизно",
    # Numbers / articles / generic
    "один", "одна", "одне", "перший", "перша", "перше",
    "все", "всі", "весь", "вся", "всього", "всіх",
}


# ── Ukrainian Temporal Patterns ───────────────────────────────────────────────

RELATIVE_DATE_PATTERNS_UK = [
    # "X днів/тижнів/місяців тому"
    (r"(\d+)\s+(?:день|дні|днів|дня)\s+тому", "days"),
    (r"(\d+)\s+(?:тиждень|тижні|тижнів|тижня)\s+тому", "weeks"),
    (r"(\d+)\s+(?:місяць|місяці|місяців|місяця)\s+тому", "months"),
    # "минулого тижня / місяця"
    (r"минулого\s+тижня", "last_week"),
    (r"минулого\s+місяця", "last_month"),
    (r"на\s+минулому\s+тижні", "last_week"),
    # "минулої [день тижня]"
    (r"минулої?\s+(?:неділі|суботи|п[''ʼ]ятниці|четверга|середи|вівторка|понеділка)", "last_weekday"),
    # "у [день тижня]" (weekday reference)
    (r"(?:в|у)\s+(понеділок|вівторок|середу|четвер|п[''ʼ]ятницю|суботу|неділю)", "weekday"),
    # "за останні X днів/тижнів"
    (r"за\s+останні\s+(\d+)\s+(?:дні|днів|тижні|тижнів)", "past_n_days"),
    (r"за\s+останній\s+(?:тиждень|місяць)", "last_week"),
    # Словесні числа
    (r"два\s+(?:тижні|тижнів)\s+тому", "two_weeks"),
    (r"три\s+(?:тижні|тижнів)\s+тому", "three_weeks"),
    (r"два\s+(?:місяці|місяців)\s+тому", "two_months"),
    (r"(?:один|кілька)\s+(?:тиждень|тижнів?)\s+тому", "one_week"),
    (r"(?:один|кілька)\s+(?:місяць|місяців?)\s+тому", "one_month"),
    # "вчора", "позавчора", "нещодавно"
    (r"\bвчора\b", "yesterday"),
    (r"\bпозавчора\b", "two_days_ago"),
    (r"\bнещодавно\b", "recently"),
    (r"\bостаннім часом\b", "recently"),
]

WEEKDAY_MAP_UK = {
    "понеділок": 0, "вівторок": 1, "середу": 2, "четвер": 3,
    "п'ятницю": 4, "пʼятницю": 4, "п\u2019ятницю": 4,
    "суботу": 5, "неділю": 6,
    "понеділка": 0, "вівторка": 1, "середи": 2, "четверга": 3,
    "п'ятниці": 4, "пʼятниці": 4, "п\u2019ятниці": 4,
    "суботи": 5, "неділі": 6,
}


def parse_temporal_range_uk(
    query: str, question_date: str
) -> Optional[Tuple[datetime, datetime]]:
    """Parse Ukrainian temporal references relative to question_date.

    Mirrors enhancements.parse_temporal_range() for Ukrainian text.
    question_date format: "2023/07/01 (Sat) 20:43"
    """
    try:
        ref_date = datetime.strptime(question_date.split(" (")[0], "%Y/%m/%d")
    except (ValueError, IndexError):
        return None

    query_lower = query.lower()

    for pattern, kind in RELATIVE_DATE_PATTERNS_UK:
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
        elif kind == "past_n_days":
            n = int(match.group(1))
            return (ref_date - timedelta(days=n + 3), ref_date)
        elif kind == "last_week":
            return (ref_date - timedelta(days=14), ref_date - timedelta(days=1))
        elif kind == "last_month":
            return (ref_date - timedelta(days=60), ref_date - timedelta(days=1))
        elif kind in ("last_weekday", "weekday"):
            day_str = match.group(1) if match.lastindex and match.lastindex >= 1 else ""
            target_wd = WEEKDAY_MAP_UK.get(day_str, 0)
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
        elif kind == "two_days_ago":
            return (ref_date - timedelta(days=3), ref_date - timedelta(days=1))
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


def parse_session_date_uk(date_str: str) -> Optional[datetime]:
    """Parse session date (same format as English version)."""
    try:
        return datetime.strptime(date_str.split(" (")[0], "%Y/%m/%d")
    except (ValueError, IndexError):
        return None


def temporal_boost_scores_uk(
    bm25_scores: List[Tuple[float, int]],
    session_dates: List[str],
    temporal_range: Tuple[datetime, datetime],
    boost_factor: float = 0.40,
) -> List[Tuple[float, int]]:
    """Boost BM25 scores for Ukrainian dataset (same logic, Ukrainian date parser)."""
    start, end = temporal_range
    boosted = []
    for score, idx in bm25_scores:
        session_dt = parse_session_date_uk(session_dates[idx]) if idx < len(session_dates) else None
        if session_dt and start <= session_dt <= end:
            score *= (1.0 + boost_factor)
        boosted.append((score, idx))
    boosted.sort(key=lambda x: -x[0])
    return boosted


# ── Ukrainian Keyword Overlap Boosting ────────────────────────────────────────

def keyword_overlap_uk(
    query_tokens: List[str], doc_tokens: List[str]
) -> float:
    """Keyword overlap excluding Ukrainian stop words."""
    q_kw = set(query_tokens) - STOP_WORDS_UK
    d_kw = set(doc_tokens) - STOP_WORDS_UK
    if not q_kw:
        return 0.0
    return len(q_kw & d_kw) / len(q_kw)


def keyword_boost_scores_uk(
    bm25_scores: List[Tuple[float, int]],
    query: str,
    corpus_texts: List[str],
    boost_weight: float = 0.30,
    tokenize_fn: Optional[Callable] = None,
) -> List[Tuple[float, int]]:
    """Boost BM25 scores by Ukrainian keyword overlap."""
    _tok = tokenize_fn or tokenize_uk
    q_tokens = _tok(query)
    boosted = []
    for score, idx in bm25_scores:
        d_tokens = _tok(corpus_texts[idx]) if idx < len(corpus_texts) else []
        overlap = keyword_overlap_uk(q_tokens, d_tokens)
        boosted_score = score * (1.0 + boost_weight * overlap)
        boosted.append((boosted_score, idx))
    boosted.sort(key=lambda x: -x[0])
    return boosted

"""Text cleaning, eligibility parsing, negation handling, and age parsing."""
import html
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NEGATION_CUES = re.compile(
    r"\b(no|not|denies|denied|without|negative for|free of|absence of|never)\b",
    re.IGNORECASE,
)
INCLUSION_HEADER = re.compile(r"inclusion criteria\s*:?", re.IGNORECASE)
EXCLUSION_HEADER = re.compile(r"exclusion criteria\s*:?", re.IGNORECASE)
AGE_PATTERN = re.compile(r"\s*(\d+(?:\.\d+)?)\s*(year|month|week|day)s?", re.IGNORECASE)
AGE_UNIT_YEARS = {"year": 1.0, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365}


def clean_text(text):
    """Unescape HTML, strip tags, and collapse spaces (keeps newlines)."""
    if not text:
        return ""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def remove_negated_clauses(text):
    """Drop clauses containing negation cues, e.g. 'no history of diabetes'."""
    clauses = re.split(r"[.;\n,]", text)
    return " ".join(c.strip() for c in clauses if c.strip() and not NEGATION_CUES.search(c))


def split_eligibility(text):
    """Return (inclusion_text, exclusion_text) from a ClinicalTrials.gov criteria block."""
    text = clean_text(text)
    m_in = INCLUSION_HEADER.search(text)
    m_ex = EXCLUSION_HEADER.search(text)
    if m_in and m_ex:
        if m_in.start() < m_ex.start():
            incl, excl = text[m_in.end():m_ex.start()], text[m_ex.end():]
        else:
            excl, incl = text[m_ex.end():m_in.start()], text[m_in.end():]
    elif m_in:
        incl, excl = text[m_in.end():], ""
    elif m_ex:
        incl, excl = "", text[m_ex.end():]
    else:
        incl, excl = text, ""
    return incl.strip(), excl.strip()


def split_criteria_lines(text):
    """Split a criteria block into individual bullet-like lines."""
    lines = []
    for raw in text.splitlines():
        line = re.sub(r"^[\s\*\-•\d\.\)]+", "", raw).strip()
        if len(line) > 3:
            lines.append(line)
    return lines


def content_tokens(text):
    """Lowercase content words, without stopwords or very short tokens."""
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in ENGLISH_STOP_WORDS}


def parse_age_years(value):
    """Parse '18 Years', '6 Months', etc. into years. Returns None for 'N/A' or empty."""
    if not value:
        return None
    m = AGE_PATTERN.match(str(value))
    if not m:
        return None
    return float(m.group(1)) * AGE_UNIT_YEARS[m.group(2).lower()]

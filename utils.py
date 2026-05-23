# utils.py — shared constants and helpers

import re
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# SEO scoring weights (must sum to 100)
# ---------------------------------------------------------------------------
SCORE_WEIGHTS = {
    "title":            15,
    "meta_description": 10,
    "headings":         10,
    "word_count":       15,
    "keyword_density":  15,
    "readability":      15,
    "links":            10,
    "images_alt":        5,
    "url_structure":     5,
}

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
MIN_WORD_COUNT       = 300
GOOD_WORD_COUNT      = 1500
MAX_KEYWORD_DENSITY  = 0.03
MIN_KEYWORD_DENSITY  = 0.005
GOOD_FLESCH_SCORE    = 60
MIN_META_LENGTH      = 120
MAX_META_LENGTH      = 160
MIN_TITLE_LENGTH     = 30
MAX_TITLE_LENGTH     = 60

# ---------------------------------------------------------------------------
# Grade labels
# ---------------------------------------------------------------------------
def get_score_grade(score: float) -> tuple:
    if score >= 80:
        return "A", "Excellent"
    elif score >= 65:
        return "B", "Good"
    elif score >= 50:
        return "C", "Needs Work"
    elif score >= 35:
        return "D", "Poor"
    else:
        return "F", "Critical"

# ---------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------
def is_valid_url(url: str) -> bool:
    try:
        result = urlparse(url)
        return result.scheme in ("http", "https") and bool(result.netloc)
    except Exception:
        return False

def clean_url(url: str) -> str:
    return url.strip().rstrip("/")

def get_domain(url: str) -> str:
    try:
        return urlparse(url).netloc.replace("www.", "")
    except Exception:
        return ""

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\x20-\x7E\n]", "", text)
    return text.strip()

def truncate(text: str, max_chars: int = 300) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."

def word_count(text: str) -> int:
    return len(text.split())

def keyword_density(text: str, keyword: str) -> float:
    if not text or not keyword:
        return 0.0
    total_words = word_count(text)
    if total_words == 0:
        return 0.0
    count = len(re.findall(re.escape(keyword.lower()), text.lower()))
    return count / total_words

# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------
def score_color(score: float) -> str:
    if score >= 75:
        return "#2ecc71"
    elif score >= 50:
        return "#f39c12"
    else:
        return "#e74c3c"

def density_status(density: float) -> tuple:
    if density < MIN_KEYWORD_DENSITY:
        return "Too low", "#e74c3c"
    elif density > MAX_KEYWORD_DENSITY:
        return "Too high (stuffing)", "#e74c3c"
    else:
        return "Good", "#2ecc71"
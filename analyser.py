# analyser.py — ML-based SEO analysis (TF-IDF, readability, scoring)

import re
import textstat
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from utils import (
    SCORE_WEIGHTS, MIN_WORD_COUNT, GOOD_WORD_COUNT,
    MAX_KEYWORD_DENSITY, MIN_KEYWORD_DENSITY,
    GOOD_FLESCH_SCORE, MIN_META_LENGTH, MAX_META_LENGTH,
    MIN_TITLE_LENGTH, MAX_TITLE_LENGTH,
    keyword_density, get_score_grade, score_color
)

try:
    STOPWORDS = set(stopwords.words("english"))
except LookupError:
    import nltk
    nltk.download("stopwords")
    STOPWORDS = set(stopwords.words("english"))


# ---------------------------------------------------------------------------
# Keyword extraction via TF-IDF
# ---------------------------------------------------------------------------

def extract_keywords(text: str, top_n: int = 20) -> list[dict]:
    """
    Extract top keywords from body text using TF-IDF.
    Returns list of {keyword, score, count, density}.
    """
    if not text or len(text.split()) < 10:
        return []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),   # single words + bigrams
        max_features=200,
        min_df=1,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform([text])
    except ValueError:
        return []

    feature_names = vectorizer.get_feature_names_out()
    scores = tfidf_matrix.toarray()[0]

    # Sort by score descending
    ranked = sorted(
        zip(feature_names, scores),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]

    words = text.lower().split()
    total_words = len(words)

    results = []
    for kw, score in ranked:
        if score == 0:
            continue
        count = len(re.findall(r'\b' + re.escape(kw) + r'\b', text.lower()))
        results.append({
            "keyword": kw,
            "tfidf_score": round(float(score), 4),
            "count": count,
            "density": round(count / total_words, 4) if total_words > 0 else 0,
        })

    return results


# ---------------------------------------------------------------------------
# Readability analysis
# ---------------------------------------------------------------------------

def analyse_readability(text: str) -> dict:
    """
    Return multiple readability scores for the body text.
    """
    if not text or len(text.split()) < 30:
        return {
            "flesch_reading_ease": 0,
            "flesch_kincaid_grade": 0,
            "gunning_fog": 0,
            "smog_index": 0,
            "avg_sentence_length": 0,
            "avg_syllables_per_word": 0,
            "reading_time_minutes": 0,
            "verdict": "Not enough text to analyse",
        }

    flesch = textstat.flesch_reading_ease(text)

    if flesch >= 80:
        verdict = "Very easy — suitable for all audiences"
    elif flesch >= 60:
        verdict = "Easy — good for general web content"
    elif flesch >= 40:
        verdict = "Moderate — may lose some readers"
    else:
        verdict = "Difficult — consider simplifying"

    word_count = len(text.split())

    return {
        "flesch_reading_ease":    round(flesch, 1),
        "flesch_kincaid_grade":   round(textstat.flesch_kincaid_grade(text), 1),
        "gunning_fog":            round(textstat.gunning_fog(text), 1),
        "smog_index":             round(textstat.smog_index(text), 1),
        "avg_sentence_length":    round(textstat.avg_sentence_length(text), 1),
        "avg_syllables_per_word": round(textstat.avg_syllables_per_word(text), 2),
        "reading_time_minutes":   round(word_count / 200, 1),  # avg 200 wpm
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Keyword gap analysis
# ---------------------------------------------------------------------------

def find_keyword_gaps(
    body_text: str,
    target_keywords: list[str],
    extracted_keywords: list[dict]
) -> dict:
    """
    Compare target keywords against what's actually in the content.
    Returns present, missing, and density info for each target keyword.
    """
    extracted_terms = {kw["keyword"].lower() for kw in extracted_keywords}
    present, missing = [], []

    for kw in target_keywords:
        kw_lower = kw.lower().strip()
        density = keyword_density(body_text, kw_lower)
        info = {
            "keyword": kw,
            "density": round(density, 4),
            "density_pct": f"{density * 100:.2f}%",
        }
        if kw_lower in extracted_terms or density > 0:
            info["status"] = "Present"
            present.append(info)
        else:
            info["status"] = "Missing"
            missing.append(info)

    return {"present": present, "missing": missing}


# ---------------------------------------------------------------------------
# Content similarity (compare to competitor URLs)
# ---------------------------------------------------------------------------

def compute_similarity(text1: str, text2: str) -> float:
    """
    Return cosine similarity (0.0–1.0) between two texts.
    """
    if not text1 or not text2:
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform([text1, text2])
        sim = cosine_similarity(matrix[0], matrix[1])[0][0]
        return round(float(sim), 3)
    except ValueError:
        return 0.0


# ---------------------------------------------------------------------------
# SEO score calculation (rule-based ML scoring)
# ---------------------------------------------------------------------------

def calculate_seo_score(scraped_data: dict, target_keywords: list[str] = None) -> dict:
    """
    Calculate a 0–100 SEO score broken down by category.
    Returns overall score, breakdown dict, and improvement tips.
    """
    if target_keywords is None:
        target_keywords = []

    breakdown = {}
    tips = []

    # --- Title ---
    title = scraped_data.get("title", "")
    if not title:
        breakdown["title"] = 0
        tips.append("Add a title tag — it's the most important on-page SEO element.")
    elif len(title) < MIN_TITLE_LENGTH:
        breakdown["title"] = 7
        tips.append(f"Title is too short ({len(title)} chars). Aim for {MIN_TITLE_LENGTH}–{MAX_TITLE_LENGTH} characters.")
    elif len(title) > MAX_TITLE_LENGTH:
        breakdown["title"] = 10
        tips.append(f"Title is too long ({len(title)} chars). Keep it under {MAX_TITLE_LENGTH} characters.")
    else:
        breakdown["title"] = SCORE_WEIGHTS["title"]

    # --- Meta description ---
    meta = scraped_data.get("meta_description", "")
    if not meta:
        breakdown["meta_description"] = 0
        tips.append("Add a meta description to improve click-through rates from search results.")
    elif len(meta) < MIN_META_LENGTH:
        breakdown["meta_description"] = 5
        tips.append(f"Meta description too short ({len(meta)} chars). Aim for {MIN_META_LENGTH}–{MAX_META_LENGTH}.")
    elif len(meta) > MAX_META_LENGTH:
        breakdown["meta_description"] = 7
        tips.append(f"Meta description too long ({len(meta)} chars). Google truncates after {MAX_META_LENGTH} chars.")
    else:
        breakdown["meta_description"] = SCORE_WEIGHTS["meta_description"]

    # --- Headings ---
    h1_count = len(scraped_data.get("h1", []))
    h2_count = len(scraped_data.get("h2", []))
    if h1_count == 0:
        breakdown["headings"] = 0
        tips.append("Add an H1 tag — every page should have exactly one.")
    elif h1_count > 1:
        breakdown["headings"] = 5
        tips.append(f"You have {h1_count} H1 tags. Use exactly one H1 per page.")
    elif h2_count == 0:
        breakdown["headings"] = 7
        tips.append("Add H2 subheadings to structure your content for readers and search engines.")
    else:
        breakdown["headings"] = SCORE_WEIGHTS["headings"]

    # --- Word count ---
    wc = scraped_data.get("word_count", 0)
    if wc < MIN_WORD_COUNT:
        breakdown["word_count"] = 0
        tips.append(f"Content is too thin ({wc} words). Aim for at least {MIN_WORD_COUNT} words.")
    elif wc < 600:
        breakdown["word_count"] = 7
        tips.append(f"Content is short ({wc} words). Expanding to 1000+ words improves ranking potential.")
    elif wc >= GOOD_WORD_COUNT:
        breakdown["word_count"] = SCORE_WEIGHTS["word_count"]
    else:
        breakdown["word_count"] = round(SCORE_WEIGHTS["word_count"] * (wc / GOOD_WORD_COUNT))

    # --- Keyword density ---
    body_text = scraped_data.get("body_text", "")
    if not target_keywords:
        breakdown["keyword_density"] = SCORE_WEIGHTS["keyword_density"] // 2
        tips.append("Enter target keywords to get a precise keyword density score.")
    else:
        densities = [keyword_density(body_text, kw) for kw in target_keywords]
        good = sum(MIN_KEYWORD_DENSITY <= d <= MAX_KEYWORD_DENSITY for d in densities)
        ratio = good / len(target_keywords)
        breakdown["keyword_density"] = round(SCORE_WEIGHTS["keyword_density"] * ratio)
        if ratio < 1:
            tips.append("Some target keywords are missing or over-used in the content.")

    # --- Readability ---
    readability = analyse_readability(body_text)
    flesch = readability["flesch_reading_ease"]
    if flesch >= GOOD_FLESCH_SCORE:
        breakdown["readability"] = SCORE_WEIGHTS["readability"]
    elif flesch >= 40:
        breakdown["readability"] = round(SCORE_WEIGHTS["readability"] * 0.7)
        tips.append("Improve readability — use shorter sentences and simpler words.")
    else:
        breakdown["readability"] = round(SCORE_WEIGHTS["readability"] * 0.3)
        tips.append("Content is very hard to read. Simplify language to retain readers.")

    # --- Links ---
    internal = len(scraped_data.get("internal_links", []))
    external = len(scraped_data.get("external_links", []))
    if internal == 0 and external == 0:
        breakdown["links"] = 0
        tips.append("Add internal links to other pages and external links to authoritative sources.")
    elif internal == 0:
        breakdown["links"] = 5
        tips.append("Add internal links to help search engines crawl your site.")
    else:
        breakdown["links"] = SCORE_WEIGHTS["links"]

    # --- Images alt text ---
    images = scraped_data.get("images", [])
    missing_alt = scraped_data.get("images_missing_alt", 0)
    if not images:
        breakdown["images_alt"] = SCORE_WEIGHTS["images_alt"]  # no images, not penalised
    elif missing_alt == 0:
        breakdown["images_alt"] = SCORE_WEIGHTS["images_alt"]
    else:
        ratio = 1 - (missing_alt / len(images))
        breakdown["images_alt"] = round(SCORE_WEIGHTS["images_alt"] * ratio)
        tips.append(f"{missing_alt} image(s) are missing alt text. Add descriptive alt attributes.")

    # --- URL structure ---
    url = scraped_data.get("url", "")
    if re.search(r"[?&=]", url) or len(url) > 100:
        breakdown["url_structure"] = 2
        tips.append("Use a clean, readable URL without excessive parameters.")
    else:
        breakdown["url_structure"] = SCORE_WEIGHTS["url_structure"]

    # --- Overall ---
    overall = sum(breakdown.values())
    grade, label = get_score_grade(overall)

    return {
        "overall":    overall,
        "grade":      grade,
        "label":      label,
        "color":      score_color(overall),
        "breakdown":  breakdown,
        "tips":       tips,
        "readability": readability,
    }


# ---------------------------------------------------------------------------
# Ranking potential prediction (simple heuristic model)
# ---------------------------------------------------------------------------

def predict_ranking_potential(seo_score: int, readability: dict, word_count: int) -> dict:
    """
    Predict a rough ranking potential score and tier.
    """
    flesch = readability.get("flesch_reading_ease", 0)
    reading_time = readability.get("reading_time_minutes", 0)

    # Weighted formula
    potential = (
        seo_score * 0.50 +
        min(flesch, 100) * 0.20 +
        min(word_count / GOOD_WORD_COUNT * 100, 100) * 0.20 +
        min(reading_time * 10, 100) * 0.10
    )
    potential = min(round(potential), 100)

    if potential >= 75:
        tier = "High"
        description = "Strong chance of ranking on page 1 with good backlinks."
    elif potential >= 50:
        tier = "Medium"
        description = "Can rank, but needs improvement in content depth or SEO."
    else:
        tier = "Low"
        description = "Unlikely to rank well without significant content improvements."

    return {
        "score": potential,
        "tier": tier,
        "description": description,
        "color": score_color(potential),
    }
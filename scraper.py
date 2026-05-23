# scraper.py — fetch and parse a URL for SEO signals

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from utils import clean_text, is_valid_url, get_domain

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# ---------------------------------------------------------------------------
# Main scraper function
# ---------------------------------------------------------------------------

def scrape_url(url: str, timeout: int = 10) -> dict:
    """
    Fetch a URL and extract all SEO-relevant signals.
    Returns a dict with all parsed data, or raises on failure.
    """
    if not is_valid_url(url):
        raise ValueError(f"Invalid URL: {url}")

    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        raise ConnectionError("Request timed out. The site took too long to respond.")
    except requests.exceptions.ConnectionError:
        raise ConnectionError("Could not connect. Check the URL and your internet connection.")
    except requests.exceptions.HTTPError as e:
        raise ConnectionError(f"HTTP error: {e.response.status_code}")

    soup = BeautifulSoup(response.text, "lxml")

    return {
        "url":              url,
        "domain":           get_domain(url),
        "status_code":      response.status_code,
        "title":            _get_title(soup),
        "meta_description": _get_meta_description(soup),
        "meta_keywords":    _get_meta_keywords(soup),
        "h1":               _get_headings(soup, "h1"),
        "h2":               _get_headings(soup, "h2"),
        "h3":               _get_headings(soup, "h3"),
        "body_text":        _get_body_text(soup),
        "word_count":       len(_get_body_text(soup).split()),
        "internal_links":   _get_links(soup, url, internal=True),
        "external_links":   _get_links(soup, url, internal=False),
        "images":           _get_images(soup, url),
        "images_missing_alt": _get_images_missing_alt(soup),
        "canonical_url":    _get_canonical(soup),
        "robots_meta":      _get_robots_meta(soup),
        "schema_markup":    _has_schema_markup(soup),
        "page_size_kb":     round(len(response.content) / 1024, 2),
    }


# ---------------------------------------------------------------------------
# Individual extraction helpers
# ---------------------------------------------------------------------------

def _get_title(soup: BeautifulSoup) -> str:
    tag = soup.find("title")
    return clean_text(tag.get_text()) if tag else ""

def _get_meta_description(soup: BeautifulSoup) -> str:
    tag = soup.find("meta", attrs={"name": "description"})
    if tag and tag.get("content"):
        return clean_text(tag["content"])
    # Try OG description as fallback
    og = soup.find("meta", attrs={"property": "og:description"})
    if og and og.get("content"):
        return clean_text(og["content"])
    return ""

def _get_meta_keywords(soup: BeautifulSoup) -> list[str]:
    tag = soup.find("meta", attrs={"name": "keywords"})
    if tag and tag.get("content"):
        return [k.strip() for k in tag["content"].split(",") if k.strip()]
    return []

def _get_headings(soup: BeautifulSoup, tag: str) -> list[str]:
    return [clean_text(h.get_text()) for h in soup.find_all(tag) if h.get_text(strip=True)]

def _get_body_text(soup: BeautifulSoup) -> str:
    # Remove script, style, nav, footer, header noise
    for noise in soup(["script", "style", "nav", "footer", "header", "aside"]):
        noise.decompose()
    paragraphs = soup.find_all(["p", "li", "td", "h1", "h2", "h3", "h4", "h5", "h6"])
    text = " ".join(tag.get_text(separator=" ") for tag in paragraphs)
    return clean_text(text)

def _get_links(soup: BeautifulSoup, base_url: str, internal: bool) -> list[str]:
    base_domain = urlparse(base_url).netloc
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        full = urljoin(base_url, href)
        parsed = urlparse(full)
        if not parsed.scheme.startswith("http"):
            continue
        is_internal = parsed.netloc == base_domain
        if internal and is_internal:
            links.append(full)
        elif not internal and not is_internal:
            links.append(full)
    return list(set(links))  # deduplicate

def _get_images(soup: BeautifulSoup, base_url: str) -> list[dict]:
    images = []
    for img in soup.find_all("img"):
        src = img.get("src", "")
        if src:
            images.append({
                "src": urljoin(base_url, src),
                "alt": img.get("alt", "").strip(),
                "has_alt": bool(img.get("alt", "").strip()),
            })
    return images

def _get_images_missing_alt(soup: BeautifulSoup) -> int:
    return sum(1 for img in soup.find_all("img") if not img.get("alt", "").strip())

def _get_canonical(soup: BeautifulSoup) -> str:
    tag = soup.find("link", attrs={"rel": "canonical"})
    return tag["href"].strip() if tag and tag.get("href") else ""

def _get_robots_meta(soup: BeautifulSoup) -> str:
    tag = soup.find("meta", attrs={"name": "robots"})
    return tag["content"].strip() if tag and tag.get("content") else "not set"

def _has_schema_markup(soup: BeautifulSoup) -> bool:
    return bool(soup.find("script", attrs={"type": "application/ld+json"}))


# ---------------------------------------------------------------------------
# Quick summary for display
# ---------------------------------------------------------------------------

def get_scrape_summary(data: dict) -> dict:
    """Return a human-readable summary of scraped data."""
    return {
        "Title":              data["title"] or "MISSING",
        "Meta description":   data["meta_description"] or "MISSING",
        "H1 tags":            len(data["h1"]),
        "H2 tags":            len(data["h2"]),
        "Word count":         data["word_count"],
        "Internal links":     len(data["internal_links"]),
        "External links":     len(data["external_links"]),
        "Images":             len(data["images"]),
        "Images missing alt": data["images_missing_alt"],
        "Schema markup":      "Yes" if data["schema_markup"] else "No",
        "Page size (KB)":     data["page_size_kb"],
    }
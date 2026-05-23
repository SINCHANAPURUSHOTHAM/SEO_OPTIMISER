# ai_engine.py — LangChain + Claude API for AI-powered SEO suggestions

import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage

load_dotenv()

# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def _get_llm(temperature: float = 0.7) -> ChatAnthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY not found. "
            "Make sure it's set in your .env file."
        )
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        anthropic_api_key=api_key,
        temperature=temperature,
        max_tokens=1500,
    )


# ---------------------------------------------------------------------------
# Chain 1 — Title & Meta suggestions
# ---------------------------------------------------------------------------

def suggest_title_and_meta(
    current_title: str,
    current_meta: str,
    body_text: str,
    target_keywords: list[str],
) -> dict:
    """
    Generate 3 optimised title tags and meta descriptions.
    """
    llm = _get_llm(temperature=0.8)

    prompt = PromptTemplate.from_template("""
You are an expert SEO copywriter. Analyse the content below and generate improved title tags and meta descriptions.

CURRENT TITLE: {title}
CURRENT META DESCRIPTION: {meta}
TARGET KEYWORDS: {keywords}
CONTENT SNIPPET: {snippet}

RULES:
- Title: 50–60 characters, include the primary keyword near the start
- Meta: 120–155 characters, compelling, include a call to action
- Write exactly 3 variations for each

FORMAT YOUR RESPONSE EXACTLY LIKE THIS:
TITLES:
1. [title here]
2. [title here]
3. [title here]

META DESCRIPTIONS:
1. [meta here]
2. [meta here]
3. [meta here]
""")

    chain = prompt | llm
    result = chain.invoke({
        "title":    current_title or "No title found",
        "meta":     current_meta or "No meta description found",
        "keywords": ", ".join(target_keywords) if target_keywords else "none provided",
        "snippet":  body_text[:800] if body_text else "No content",
    })

    return _parse_title_meta_response(result.content)


def _parse_title_meta_response(text: str) -> dict:
    titles, metas = [], []
    section = None
    for line in text.strip().splitlines():
        line = line.strip()
        if line.upper().startswith("TITLES"):
            section = "titles"
        elif line.upper().startswith("META"):
            section = "metas"
        elif line and line[0].isdigit() and ". " in line:
            content = line.split(". ", 1)[1].strip()
            if section == "titles":
                titles.append(content)
            elif section == "metas":
                metas.append(content)
    return {"titles": titles, "meta_descriptions": metas}


# ---------------------------------------------------------------------------
# Chain 2 — Keyword integration suggestions
# ---------------------------------------------------------------------------

def suggest_keyword_integration(
    body_text: str,
    missing_keywords: list[str],
    present_keywords: list[str],
) -> str:
    """
    Suggest where and how to naturally integrate missing keywords.
    """
    if not missing_keywords:
        return "Great news — all your target keywords are already present in the content!"

    llm = _get_llm(temperature=0.6)

    prompt = PromptTemplate.from_template("""
You are an SEO content strategist. A writer needs help naturally integrating missing keywords.

CONTENT SNIPPET (first 1000 chars):
{snippet}

KEYWORDS ALREADY PRESENT: {present}
MISSING KEYWORDS TO ADD: {missing}

Provide specific, actionable suggestions for where and how to naturally add the missing keywords.
For each missing keyword:
- Suggest which section of the article to add it
- Provide a sample sentence using the keyword naturally
- Mention how many times it should appear (target density: 0.5%–2%)

Keep your response concise and practical. Max 400 words.
""")

    chain = prompt | llm
    result = chain.invoke({
        "snippet": body_text[:1000],
        "present": ", ".join(present_keywords) if present_keywords else "none",
        "missing": ", ".join(missing_keywords),
    })
    return result.content


# ---------------------------------------------------------------------------
# Chain 3 — Content rewrite / improvement
# ---------------------------------------------------------------------------

def rewrite_for_seo(
    section_text: str,
    target_keywords: list[str],
    readability_score: float,
) -> str:
    """
    Rewrite a section of content for better SEO and readability.
    """
    llm = _get_llm(temperature=0.75)

    prompt = PromptTemplate.from_template("""
You are an expert SEO content writer. Rewrite the following content section to:
1. Naturally include the target keywords (don't stuff them)
2. Improve readability (target Flesch score 60+, use shorter sentences)
3. Add value — make it more informative and engaging
4. Keep approximately the same length

TARGET KEYWORDS: {keywords}
CURRENT READABILITY SCORE: {readability}/100 (higher = easier to read)

ORIGINAL CONTENT:
{content}

Write the improved version below. Do not add explanations — just the rewritten content.
""")

    chain = prompt | llm
    result = chain.invoke({
        "keywords":    ", ".join(target_keywords) if target_keywords else "none provided",
        "readability": readability_score,
        "content":     section_text[:2000],
    })
    return result.content


# ---------------------------------------------------------------------------
# Chain 4 — Overall SEO strategy summary
# ---------------------------------------------------------------------------

def generate_seo_strategy(
    url: str,
    seo_score: int,
    grade: str,
    tips: list[str],
    missing_keywords: list[str],
    readability_verdict: str,
    word_count: int,
) -> str:
    """
    Generate a concise, prioritised SEO action plan.
    """
    llm = _get_llm(temperature=0.5)

    prompt = PromptTemplate.from_template("""
You are an SEO consultant. Based on the analysis below, write a clear, prioritised action plan.

URL: {url}
SEO SCORE: {score}/100 (Grade: {grade})
WORD COUNT: {word_count}
READABILITY: {readability}
MISSING KEYWORDS: {missing}
ISSUES FOUND:
{tips}

Write a prioritised action plan with:
1. Top 3 quick wins (can be done today)
2. Medium-term improvements (this week)
3. Long-term strategy (this month)

Be specific, practical, and concise. Max 350 words.
""")

    chain = prompt | llm
    result = chain.invoke({
        "url":         url,
        "score":       seo_score,
        "grade":       grade,
        "word_count":  word_count,
        "readability": readability_verdict,
        "missing":     ", ".join(missing_keywords) if missing_keywords else "none",
        "tips":        "\n".join(f"- {t}" for t in tips) if tips else "No major issues found.",
    })
    return result.content
# app.py — Streamlit SEO Content Optimizer UI

import streamlit as st
import pandas as pd
from scraper import scrape_url, get_scrape_summary
from analyser import (
    extract_keywords,
    analyse_readability,
    find_keyword_gaps,
    calculate_seo_score,
    predict_ranking_potential,
    compute_similarity,
)
from ai_engine import (
    suggest_title_and_meta,
    suggest_keyword_integration,
    rewrite_for_seo,
    generate_seo_strategy,
)
from utils import get_score_grade, score_color, truncate

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SEO Content Optimizer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar — inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🔍 SEO Optimizer")
    st.markdown("Analyse any article or blog post for SEO performance.")
    st.divider()

    url_input = st.text_input(
        "Article URL",
        placeholder="https://example.com/your-article",
    )

    keywords_input = st.text_area(
        "Target Keywords (one per line)",
        placeholder="seo optimization\ncontent marketing\nblog ranking",
        height=120,
    )

    st.divider()
    analyse_btn = st.button("🚀 Analyse", use_container_width=True, type="primary")
    st.caption("Tip: add target keywords for the best analysis.")

# ---------------------------------------------------------------------------
# Helper — render a score gauge as a big coloured metric
# ---------------------------------------------------------------------------
def render_score_card(label: str, score: float, max_score: float = 100, suffix: str = ""):
    color = score_color(score if max_score == 100 else (score / max_score) * 100)
    st.markdown(
        f"""
        <div style="
            background: {color}18;
            border: 1.5px solid {color};
            border-radius: 12px;
            padding: 18px 12px;
            text-align: center;
        ">
            <div style="font-size:2rem; font-weight:700; color:{color}">
                {int(score)}{suffix}
            </div>
            <div style="font-size:0.85rem; color:#888; margin-top:4px">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
if not analyse_btn:
    # Landing state
    st.markdown("## 👋 Welcome to the SEO Content Optimizer")
    st.markdown(
        "Enter a URL in the sidebar and click **Analyse** to get:\n"
        "- 📊 SEO score with detailed breakdown\n"
        "- 🔑 Keyword extraction and gap analysis\n"
        "- 📖 Readability metrics\n"
        "- 🤖 AI-powered content suggestions (title, meta, rewrites)\n"
        "- 📈 Ranking potential prediction"
    )
    st.info("💡 No API calls are made until you click Analyse.")
    st.stop()

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
if not url_input.strip():
    st.error("Please enter a URL in the sidebar.")
    st.stop()

target_keywords = [
    k.strip().lower()
    for k in keywords_input.strip().splitlines()
    if k.strip()
]

# ---------------------------------------------------------------------------
# Step 1 — Scrape
# ---------------------------------------------------------------------------
with st.spinner("🌐 Fetching and parsing the article..."):
    try:
        scraped = scrape_url(url_input.strip())
    except Exception as e:
        st.error(f"Could not fetch the URL: {e}")
        st.stop()

st.success(f"✅ Scraped **{scraped['domain']}** — {scraped['word_count']} words found")

# ---------------------------------------------------------------------------
# Step 2 — Analyse
# ---------------------------------------------------------------------------
with st.spinner("🧠 Running SEO and ML analysis..."):
    keywords_extracted = extract_keywords(scraped["body_text"], top_n=20)
    readability        = analyse_readability(scraped["body_text"])
    seo_result         = calculate_seo_score(scraped, target_keywords)
    ranking            = predict_ranking_potential(
                             seo_result["overall"],
                             readability,
                             scraped["word_count"]
                         )
    keyword_gaps       = find_keyword_gaps(
                             scraped["body_text"],
                             target_keywords,
                             keywords_extracted
                         ) if target_keywords else {"present": [], "missing": []}

# ---------------------------------------------------------------------------
# Score overview row
# ---------------------------------------------------------------------------
st.markdown("## 📊 SEO Score Overview")
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_score_card("Overall SEO Score", seo_result["overall"])
with c2:
    render_score_card("Readability (Flesch)", readability["flesch_reading_ease"])
with c3:
    render_score_card("Word Count", scraped["word_count"], max_score=2000, suffix=" words")
with c4:
    render_score_card("Ranking Potential", ranking["score"])

grade, label = seo_result["grade"], seo_result["label"]
st.markdown(f"**Grade: {grade} — {label}**")
st.progress(seo_result["overall"] / 100)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 SEO Breakdown",
    "🔑 Keywords",
    "📖 Readability",
    "🤖 AI Suggestions",
    "📄 Raw Data",
])

# ---- Tab 1: SEO Breakdown ----
with tab1:
    st.subheader("Score breakdown by category")
    breakdown_df = pd.DataFrame([
        {"Category": k.replace("_", " ").title(),
         "Score": v,
         "Max": __import__("utils").SCORE_WEIGHTS.get(k, 10)}
        for k, v in seo_result["breakdown"].items()
    ])
    breakdown_df["Pct"] = (breakdown_df["Score"] / breakdown_df["Max"] * 100).round(0)
    st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

    if seo_result["tips"]:
        st.subheader("💡 Improvement tips")
        for tip in seo_result["tips"]:
            st.warning(f"• {tip}")
    else:
        st.success("No major SEO issues found!")

    st.subheader("Page summary")
    summary = get_scrape_summary(scraped)
    for k, v in summary.items():
        st.markdown(f"**{k}:** {v}")

# ---- Tab 2: Keywords ----
with tab2:
    st.subheader("Top extracted keywords (TF-IDF)")
    if keywords_extracted:
        kw_df = pd.DataFrame(keywords_extracted)
        kw_df.columns = ["Keyword", "TF-IDF Score", "Count", "Density"]
        st.dataframe(kw_df, use_container_width=True, hide_index=True)
    else:
        st.info("Not enough content to extract keywords.")

    if target_keywords:
        st.subheader("🎯 Keyword gap analysis")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("✅ **Present keywords**")
            if keyword_gaps["present"]:
                st.dataframe(pd.DataFrame(keyword_gaps["present"]), use_container_width=True, hide_index=True)
            else:
                st.info("None of your target keywords were found.")
        with col_b:
            st.markdown("❌ **Missing keywords**")
            if keyword_gaps["missing"]:
                st.dataframe(pd.DataFrame(keyword_gaps["missing"]), use_container_width=True, hide_index=True)
            else:
                st.success("All target keywords are present!")

# ---- Tab 3: Readability ----
with tab3:
    st.subheader("Readability analysis")
    r = readability
    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.metric("Flesch Reading Ease", r["flesch_reading_ease"], help="60+ is good for web content")
        st.metric("Flesch-Kincaid Grade", r["flesch_kincaid_grade"], help="US school grade level")
    with rc2:
        st.metric("Gunning Fog Index", r["gunning_fog"], help="Lower is easier to read")
        st.metric("Avg Sentence Length", f"{r['avg_sentence_length']} words")
    with rc3:
        st.metric("Reading Time", f"{r['reading_time_minutes']} min")
        st.metric("Avg Syllables/Word", r["avg_syllables_per_word"])

    st.info(f"**Verdict:** {r['verdict']}")

    st.subheader("📈 Ranking potential")
    st.markdown(f"**Score: {ranking['score']}/100 — {ranking['tier']} potential**")
    st.progress(ranking["score"] / 100)
    st.caption(ranking["description"])

# ---- Tab 4: AI Suggestions ----
with tab4:
    st.subheader("🤖 AI-powered SEO suggestions")
    st.caption("Each section calls the Claude API — results take 5–15 seconds each.")

    # Title & Meta
    with st.expander("✏️ Optimised titles & meta descriptions", expanded=True):
        if st.button("Generate title & meta suggestions"):
            with st.spinner("Generating with Claude..."):
                try:
                    tm = suggest_title_and_meta(
                        scraped["title"],
                        scraped["meta_description"],
                        scraped["body_text"],
                        target_keywords,
                    )
                    st.markdown("**Suggested titles:**")
                    for i, t in enumerate(tm["titles"], 1):
                        st.code(f"{i}. {t}")
                    st.markdown("**Suggested meta descriptions:**")
                    for i, m in enumerate(tm["meta_descriptions"], 1):
                        st.code(f"{i}. {m}")
                except Exception as e:
                    st.error(f"AI error: {e}")

    # Keyword integration
    with st.expander("🔑 Keyword integration advice"):
        if st.button("Generate keyword suggestions"):
            with st.spinner("Generating with Claude..."):
                try:
                    missing = [k["keyword"] for k in keyword_gaps.get("missing", [])]
                    present = [k["keyword"] for k in keyword_gaps.get("present", [])]
                    advice = suggest_keyword_integration(
                        scraped["body_text"], missing, present
                    )
                    st.markdown(advice)
                except Exception as e:
                    st.error(f"AI error: {e}")

    # Content rewrite
    with st.expander("✍️ Content rewrite"):
        section_to_rewrite = st.text_area(
            "Paste a paragraph or section to rewrite:",
            height=150,
            placeholder="Paste a section from the article here..."
        )
        if st.button("Rewrite for SEO"):
            if not section_to_rewrite.strip():
                st.warning("Paste some content above first.")
            else:
                with st.spinner("Rewriting with Claude..."):
                    try:
                        rewritten = rewrite_for_seo(
                            section_to_rewrite,
                            target_keywords,
                            readability["flesch_reading_ease"],
                        )
                        st.markdown("**Rewritten version:**")
                        st.markdown(rewritten)
                    except Exception as e:
                        st.error(f"AI error: {e}")

    # Strategy
    with st.expander("📋 Full SEO action plan"):
        if st.button("Generate action plan"):
            with st.spinner("Generating strategy with Claude..."):
                try:
                    missing_kws = [k["keyword"] for k in keyword_gaps.get("missing", [])]
                    strategy = generate_seo_strategy(
                        url=scraped["url"],
                        seo_score=seo_result["overall"],
                        grade=seo_result["grade"],
                        tips=seo_result["tips"],
                        missing_keywords=missing_kws,
                        readability_verdict=readability["verdict"],
                        word_count=scraped["word_count"],
                    )
                    st.markdown(strategy)
                except Exception as e:
                    st.error(f"AI error: {e}")

# ---- Tab 5: Raw Data ----
with tab5:
    st.subheader("Raw scraped data")
    st.json({
        "url":              scraped["url"],
        "title":            scraped["title"],
        "meta_description": scraped["meta_description"],
        "h1":               scraped["h1"],
        "h2":               scraped["h2"][:5],
        "word_count":       scraped["word_count"],
        "internal_links":   scraped["internal_links"][:5],
        "external_links":   scraped["external_links"][:5],
        "images_count":     len(scraped["images"]),
        "images_missing_alt": scraped["images_missing_alt"],
        "schema_markup":    scraped["schema_markup"],
        "canonical_url":    scraped["canonical_url"],
        "robots_meta":      scraped["robots_meta"],
        "page_size_kb":     scraped["page_size_kb"],
    })

    st.subheader("Body text preview")
    st.text_area("First 1000 characters", value=scraped["body_text"][:1000], height=200, disabled=True)
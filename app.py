import hashlib
import html
import json
import logging
from pathlib import Path

import streamlit as st

# -------------------- PAGE CONFIG -------------------- #
st.set_page_config(
    page_title="AI Resume Parser",
    page_icon="📄",
    layout="wide"
)

# -------------------- IMPORTS -------------------- #
from config import MAX_ANALYSES_PER_SESSION, MAX_FILE_MB, MAX_PAGES
from llm import TRANSIENT_ERRORS, ai_available, analyze_resume
from utils import PDFError, extract_text_from_pdf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

BASE_DIR = Path(__file__).resolve().parent
APP_VERSION = "1.1.0"


# ==========================================================
# UI HELPERS
# ==========================================================

def sanitize_text(value):
    if value is None:
        return ""
    return html.escape(str(value)).replace("\n", "<br>")


def section_title(title, icon):
    st.markdown(
        f"""
        <h3 style="
            color:white;
            margin:28px 0 16px;
            font-size:24px;
            font-weight:700;
        ">
            {icon} {sanitize_text(title)}
        </h3>
        """,
        unsafe_allow_html=True
    )


def skill_badges(skills):
    badges = " ".join(
        f'<span class="badge">{sanitize_text(skill)}</span>' for skill in skills
    )
    st.markdown(badges, unsafe_allow_html=True)


def safe_link(url):
    """Render a URL as a link only if it is http(s); otherwise as escaped text."""
    url = str(url).strip()
    if not url:
        return ""
    href = url if url.lower().startswith(("http://", "https://")) else f"https://{url}"
    if any(c in href for c in '<>"\' '):
        return sanitize_text(url)
    return (
        f'<a href="{html.escape(href, quote=True)}" target="_blank" '
        f'rel="noopener noreferrer">{sanitize_text(url)}</a>'
    )


def date_range(start, end):
    return " – ".join(part for part in (start, end) if part)


def card(inner_html):
    st.markdown(
        f"""
        <div style="background:#111827; padding:20px; border-radius:12px;
        border:1px solid #334155; margin-bottom:12px;">
        {inner_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# -------------------- CACHED PIPELINE -------------------- #
# Streamlit reruns this script on every interaction. Caching on the file
# bytes means each resume is extracted and sent to Gemini only once.

class _DoNotCache(Exception):
    """Carries a result out of a cached function without caching it."""

    def __init__(self, result):
        super().__init__("transient result")
        self.result = result


@st.cache_data(show_spinner=False, max_entries=64, ttl=3600)
def _extract(pdf_bytes):
    # OCR can take a minute, so extraction is cached on its own.
    return extract_text_from_pdf(pdf_bytes)


@st.cache_data(show_spinner=False, max_entries=64, ttl=3600)
def _analyze(text):
    result = analyze_resume(text)
    # Don't cache a fallback caused by a temporary Gemini problem, so that
    # retrying (or re-uploading) calls Gemini again. Exceptions aren't cached.
    if result["meta"].get("error_kind") in TRANSIENT_ERRORS:
        raise _DoNotCache(result)
    return result


def process_resume(pdf_bytes):
    text, used_ocr = _extract(pdf_bytes)
    try:
        result = _analyze(text)
    except _DoNotCache as transient:
        result = transient.result
    result = {**result, "meta": {**result["meta"], "used_ocr": used_ocr}}
    return result


FALLBACK_REASONS = {
    "no_key": "Gemini AI is not configured on this server (no API key).",
    "not_installed": "The Gemini library is not installed on this server.",
    "auth": "The server's Gemini API key was rejected.",
    "quota": "The Gemini API usage limit has been reached. Please try again in a few minutes.",
    "overloaded": "Gemini is overloaded right now. Please try again in a minute.",
    "bad_response": "Gemini returned an unreadable response.",
    "other": "Gemini returned an unexpected error.",
}


# -------------------- LOAD CSS -------------------- #
def load_css():
    css_path = BASE_DIR / "css" / "style.css"
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


load_css()


# -------------------- HEADER -------------------- #
st.markdown("""
<div class="hero">

<h1 class="hero-title">
🤖 AI Resume Parser
</h1>

<p class="hero-subtitle">
AI-Powered Resume Parsing with Google Gemini
</p>

<p class="hero-description">
Extract structured information from resumes in seconds using Artificial Intelligence.
</p>

</div>
""", unsafe_allow_html=True)

st.divider()

if not ai_available():
    st.info(
        "ℹ️ Gemini AI is not configured (no `GEMINI_API_KEY`), so the app is "
        "running with its basic rule-based parser."
    )


# -------------------- FILE UPLOADER -------------------- #
st.markdown("### 📄 Upload Resume")

uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["pdf"],
    help=(
        f"PDF only, up to {MAX_FILE_MB} MB and {MAX_PAGES} pages. "
        "The resume text is sent to Google Gemini for analysis and is not stored by this app."
    ),
    label_visibility="collapsed",
)
st.caption(
    f"PDF up to {MAX_FILE_MB} MB / {MAX_PAGES} pages. "
    "🔒 Your resume is processed in memory and sent to Google Gemini for analysis; this app does not store it."
)


# ===========================================================
#                      MAIN APPLICATION
# ===========================================================

if uploaded_file:

    pdf_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Per-session cap on new analyses, to protect the API quota of a public demo.
    analyzed = st.session_state.setdefault("analyzed_files", set())
    if file_hash not in analyzed and len(analyzed) >= MAX_ANALYSES_PER_SESSION:
        st.error(
            f"❌ You have reached the limit of {MAX_ANALYSES_PER_SESSION} resumes per session. "
            "Please refresh the page later to analyze more."
        )
        st.stop()

    with st.spinner("🤖 Analyzing your resume… (scanned PDFs can take up to a minute)"):
        try:
            ai_response = process_resume(pdf_bytes)
        except PDFError as exc:
            st.error(f"❌ {exc}")
            st.stop()
        except Exception:
            logger.exception("Unexpected error while processing resume")
            st.error("❌ Something went wrong while processing this resume. Please try another file.")
            st.stop()

    analyzed.add(file_hash)
    meta = ai_response.get("meta", {})

    if meta.get("source") == "gemini":
        st.success("✅ Resume analyzed with Gemini AI.")
    else:
        kind = meta.get("error_kind", "")
        reason = FALLBACK_REASONS.get(kind, "Gemini AI was unavailable.")
        st.warning(
            f"⚠️ {reason} These results come from a basic rule-based parser and may be incomplete."
        )
        if kind in TRANSIENT_ERRORS:
            st.button("🔄 Try Gemini again", help="Re-run the analysis with Gemini AI.")
        if meta.get("error"):
            logger.warning("Fallback used (%s): %s", kind, meta["error"])

    if meta.get("used_ocr"):
        st.info("🔎 This PDF had no text layer, so the text was read with OCR. Check the details for errors.")

    for warning in meta.get("warnings", []):
        st.warning(f"⚠️ {warning}")

    # ==========================================================
    # PROFILE + SKILLS
    # ==========================================================

    left, right = st.columns(2, gap="large")

    with left:

        name = sanitize_text(ai_response.get("name") or "Not Available")
        email = sanitize_text(ai_response.get("email") or "Not Available")
        phone = sanitize_text(ai_response.get("phone") or "Not Available")

        st.markdown(f"""
        <div class="card">

        <h3>👤 Candidate Information</h3>

        <p><b>Name</b><br>{name}</p>

        <p><b>Email</b><br>{email}</p>

        <p><b>Phone</b><br>{phone}</p>

        </div>
        """, unsafe_allow_html=True)

    with right:

        section_title("Skills", "💻")

        skills = ai_response.get("skills", [])
        if skills:
            skill_badges(skills)
        else:
            st.caption("No skills detected.")

    # ==========================================================
    # ATS SCORE
    # ==========================================================

    ats_score = ai_response.get("ats_score", 0)
    breakdown = ai_response.get("score_breakdown", {})

    section_title("ATS Resume Score", "⭐")

    st.progress(ats_score / 100)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Completeness",
            f"{breakdown.get('completeness', 0)}/100",
            help="Calculated from which sections and details the resume contains.",
        )
    with col2:
        st.metric("Overall Score", f"{ats_score}/100")
    with col3:
        quality = breakdown.get("quality")
        st.metric(
            "Writing Quality",
            "N/A" if quality is None else f"{quality}/100",
            help="Rated by Gemini AI: clarity, action verbs and quantified impact.",
        )

    if ats_score >= 90:
        st.success("🌟 Excellent Resume")
    elif ats_score >= 75:
        st.success("✅ Good Resume")
    elif ats_score >= 60:
        st.warning("⚠️ Average Resume")
    else:
        st.error("❌ Resume Needs Improvement")

    # ==========================================================
    # PROFESSIONAL SUMMARY
    # ==========================================================

    summary = ai_response.get("summary", "")

    if summary:

        section_title("Professional Summary", "📝")

        st.markdown(f"""
        <div class="summary-box">
        {sanitize_text(summary)}
        </div>
        """, unsafe_allow_html=True)

    # ==========================================================
    # EXPERIENCE
    # ==========================================================

    experience = ai_response.get("experience", [])

    if experience:

        section_title("Work Experience", "💼")

        for job in experience:
            heading = " · ".join(
                sanitize_text(part) for part in (job.get("role"), job.get("company")) if part
            )
            lines = [f"<h3>{heading}</h3>"] if heading else []
            dates = date_range(job.get("start_date"), job.get("end_date"))
            if dates:
                lines.append(f"<p>📅 {sanitize_text(dates)}</p>")
            if job.get("location"):
                lines.append(f"<p>📍 {sanitize_text(job['location'])}</p>")
            if job.get("highlights"):
                items = "".join(f"<li>{sanitize_text(h)}</li>" for h in job["highlights"])
                lines.append(f"<ul>{items}</ul>")
            card("".join(lines))

    # ==========================================================
    # EDUCATION
    # ==========================================================

    education = ai_response.get("education", [])

    if education:

        section_title("Education", "🎓")

        for edu in education:
            lines = [f"<h3>{sanitize_text(edu['degree'])}</h3>"] if edu.get("degree") else []
            if edu.get("institution"):
                lines.append(f"<p>🏫 {sanitize_text(edu['institution'])}</p>")
            if edu.get("location"):
                lines.append(f"<p>📍 {sanitize_text(edu['location'])}</p>")
            dates = date_range(edu.get("start_date"), edu.get("end_date"))
            if dates:
                lines.append(f"<p>📅 {sanitize_text(dates)}</p>")
            if edu.get("grade"):
                lines.append(f"<p>🎖 {sanitize_text(edu['grade'])}</p>")
            card("".join(lines))

    # ==========================================================
    # PROJECTS
    # ==========================================================

    projects = ai_response.get("projects", [])

    if projects:

        section_title("Projects", "📂")

        for project in projects:
            # st.expander labels are rendered as markdown, not HTML, so use the raw title.
            title = project.get("title") or "Untitled Project"
            desc = sanitize_text(project.get("description") or "No description available.")
            tech = project.get("technologies", [])

            with st.expander(f"🚀 {title}", expanded=False):
                st.markdown(f"""
                <div class="project-description">
                {desc}
                </div>
                """, unsafe_allow_html=True)

                if tech:
                    st.markdown("#### 🛠 Technologies")
                    skill_badges(tech)

    # ==========================================================
    # CERTIFICATIONS
    # ==========================================================

    certifications = ai_response.get("certifications", [])

    if certifications:

        section_title("Certifications", "📜")

        for cert in certifications:
            st.markdown(f"""
            <div class="simple-card">
                <b>{sanitize_text(cert.get("name"))}</b><br>
                <span>{sanitize_text(cert.get("issuer"))}</span><br>
                <small>{sanitize_text(cert.get("year"))}</small>
            </div>
            """, unsafe_allow_html=True)

    # ==========================================================
    # ACHIEVEMENTS
    # ==========================================================

    achievements = ai_response.get("achievements", [])

    if achievements:

        section_title("Achievements", "🏆")

        for achievement in achievements:
            st.markdown(f"✅ {sanitize_text(achievement)}", unsafe_allow_html=True)

    # ==========================================================
    # PROFESSIONAL LINKS
    # ==========================================================

    github = ai_response.get("github", "")
    linkedin = ai_response.get("linkedin", "")

    if github or linkedin:

        section_title("Professional Links", "🔗")

        links = []
        if github:
            links.append(f"<p><b>GitHub:</b> {safe_link(github)}</p>")
        if linkedin:
            links.append(f"<p><b>LinkedIn:</b> {safe_link(linkedin)}</p>")

        st.markdown("".join(links), unsafe_allow_html=True)

    # ==========================================================
    # SUGGESTIONS
    # ==========================================================

    suggestions = ai_response.get("suggestions", [])

    if suggestions:

        is_ai = meta.get("source") == "gemini"
        section_title("AI Suggestions" if is_ai else "General Suggestions", "💡")

        for suggestion in suggestions:
            st.markdown(f"""
            <div class="suggestion-card">
                ✅ {sanitize_text(suggestion)}
            </div>
            """, unsafe_allow_html=True)

    # ==========================================================
    # EXPORT
    # ==========================================================

    section_title("Export", "⬇️")

    export = {k: v for k, v in ai_response.items() if k != "meta"}
    export["source"] = meta.get("source")
    export_name = Path(uploaded_file.name).stem or "resume"

    st.download_button(
        "Download parsed resume (JSON)",
        data=json.dumps(export, indent=2, ensure_ascii=False),
        file_name=f"{export_name}_parsed.json",
        mime="application/json",
        on_click="ignore",
    )


# -------------------- FOOTER -------------------- #
st.markdown("---")

st.markdown(f"""
<div class="footer">

<h3>🤖 AI Resume Parser</h3>

<p>
Powered by Google Gemini AI
</p>

<p>
Designed & Developed by <b>Tushar Patel</b>
</p>

<p style="font-size:13px;">
AI-Powered Resume Parsing System • Version {APP_VERSION}
</p>

</div>
""", unsafe_allow_html=True)

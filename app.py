import html
from pathlib import Path

import streamlit as st

# -------------------- PAGE CONFIG -------------------- #
st.set_page_config(
    page_title="AI Resume Parser",
    page_icon="📄",
    layout="wide"
)

# -------------------- IMPORTS -------------------- #
from utils import extract_text_from_pdf
from llm import analyze_resume

BASE_DIR = Path(__file__).resolve().parent


# ==========================================================
# UI HELPERS
# ==========================================================

def is_non_empty(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(is_non_empty(item) for item in value)
    return bool(value)


def sanitize_text(value):
    if value is None:
        return ""
    return html.escape(str(value)).replace("\n", "<br>")


def section_title(title, icon):
    st.markdown(
        f"""
        <h3 style="
            color:white;
            margin-bottom:20px;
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
    if not href.lower().startswith(("http://", "https://")) or any(c in href for c in '<>"\' '):
        return sanitize_text(url)
    return f'<a href="{html.escape(href, quote=True)}" target="_blank" rel="noopener noreferrer">{sanitize_text(url)}</a>'


# -------------------- CACHED PIPELINE -------------------- #
# Streamlit reruns this script on every interaction. Caching on the file
# bytes means each resume is extracted and sent to Gemini only once.

@st.cache_data(show_spinner=False, max_entries=32)
def process_resume(pdf_bytes):
    resume_text = extract_text_from_pdf(pdf_bytes)
    return analyze_resume(resume_text)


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


# -------------------- FILE UPLOADER -------------------- #
st.markdown("### 📄 Upload Resume")

uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["pdf"],
    help="Upload a PDF resume to begin AI parsing. Its text is sent to Google Gemini for analysis.",
    label_visibility="collapsed",
)


# ===========================================================
#                      MAIN APPLICATION
# ===========================================================

if uploaded_file:

    st.success("✅ Resume uploaded successfully.")

    with st.spinner("🤖 Gemini AI is analyzing your resume..."):
        try:
            ai_response = process_resume(uploaded_file.getvalue())
        except Exception as exc:
            st.error(f"❌ Could not read this PDF: {exc}")
            st.stop()

    if ai_response.get("_source") == "fallback":
        st.warning(
            "⚠️ Gemini AI was unavailable, so these results come from a basic "
            "rule-based parser. The score and suggestions are rough estimates.\n\n"
            f"Reason: {ai_response.get('_error', 'unknown')}"
        )

    # ==========================================================
    # PROFILE + SKILLS
    # ==========================================================

    left, right = st.columns(2, gap="large")

    # ---------------- Candidate ---------------- #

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

    # ---------------- Skills ---------------- #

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

    section_title("ATS Resume Score", "⭐")

    st.progress(ats_score / 100)

    col1, col2, col3 = st.columns([1, 1, 1])

    with col2:
        st.metric(
            label="Overall Score",
            value=f"{ats_score}/100"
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
    # EDUCATION
    # ==========================================================

    valid_education = [
        edu for edu in ai_response.get("education", [])
        if any(is_non_empty(edu.get(key)) for key in ("degree", "institution", "location", "start_date", "end_date", "grade"))
    ]

    if valid_education:

        section_title("Education", "🎓")

        for edu in valid_education:
            degree = sanitize_text(edu.get("degree"))
            institution = sanitize_text(edu.get("institution"))
            location = sanitize_text(edu.get("location"))
            start_date = sanitize_text(edu.get("start_date"))
            end_date = sanitize_text(edu.get("end_date"))
            grade = sanitize_text(edu.get("grade"))

            lines = [f"<h3>{degree}</h3>"] if degree else []
            if institution:
                lines.append(f"<p>🏫 {institution}</p>")
            if location:
                lines.append(f"<p>📍 {location}</p>")
            if start_date or end_date:
                lines.append(f"<p>📅 {' - '.join(d for d in (start_date, end_date) if d)}</p>")
            if grade:
                lines.append(f"<p>🎖 {grade}</p>")

            st.markdown(f"""
            <div style="background:#111827;
            padding:20px;
            border-radius:12px;
            border:1px solid #334155;
            margin-bottom:12px;">
            {''.join(lines)}
            </div>
            """, unsafe_allow_html=True)

    # ==========================================================
    # PROJECTS
    # ==========================================================

    valid_projects = [
        project for project in ai_response.get("projects", [])
        if any(is_non_empty(project.get(key)) for key in ("title", "description", "technologies"))
    ]

    if valid_projects:

        section_title("Projects", "📂")

        for project in valid_projects:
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

    valid_certifications = [
        cert for cert in ai_response.get("certifications", [])
        if any(is_non_empty(cert.get(key)) for key in ("name", "issuer", "year"))
    ]

    if valid_certifications:

        section_title("Certifications", "📜")

        for cert in valid_certifications:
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

    valid_achievements = [a for a in ai_response.get("achievements", []) if is_non_empty(a)]

    if valid_achievements:

        section_title("Achievements", "🏆")

        for achievement in valid_achievements:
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
    # PROFESSIONAL SUMMARY
    # ==========================================================

    summary = ai_response.get("summary", "")

    if is_non_empty(summary):

        section_title("Professional Summary", "📝")

        st.markdown(f"""
        <div class="summary-box">
        {sanitize_text(summary)}
        </div>
        """, unsafe_allow_html=True)

    # ==========================================================
    # AI SUGGESTIONS
    # ==========================================================

    valid_suggestions = [s for s in ai_response.get("suggestions", []) if is_non_empty(s)]

    if valid_suggestions:

        is_ai = ai_response.get("_source") == "gemini"
        section_title("AI Suggestions" if is_ai else "General Suggestions", "💡")

        for suggestion in valid_suggestions:
            st.markdown(f"""
            <div class="suggestion-card">
                ✅ {sanitize_text(suggestion)}
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div class="footer">

    <h3>🤖 AI Resume Parser</h3>

    <p>
    Powered by Google Gemini AI
    </p>

    <p>
    Designed & Developed by <b>Tushar Patel</b>
    </p>

    <p style="font-size:13px;">
    AI-Powered Resume Parsing System • Version 1.0
    </p>

    </div>
    """, unsafe_allow_html=True)

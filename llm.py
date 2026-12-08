import json
import logging
import re

from config import GEMINI_API_KEY

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover - optional dependency
    genai = None

logger = logging.getLogger(__name__)

model = None
if genai is not None and GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.5-flash")


def _fallback_parse_resume(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    name = ""
    email = ""
    phone = ""
    skills = []
    education = []
    projects = []
    certifications = []
    achievements = []
    summary = ""

    email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text)
    if email_match:
        email = email_match.group(0)

    for phone_match in re.finditer(r"(\+?\d[\d\s().-]{7,}\d)", text):
        candidate = phone_match.group(1).strip()
        # Skip date ranges such as "2020-2024" or "2020 - 2024".
        if re.fullmatch(r"\d{4}\s*[-.]\s*\d{4}", candidate):
            continue
        phone = candidate
        break

    for line in lines:
        lowered = line.lower()
        if lowered in {"resume", "curriculum vitae", "cv", "bio data", "biodata"}:
            continue
        if not name and not re.search(r"@|\+\d|skills:|education:|projects:|certification", lowered):
            words = re.findall(r"[A-Za-z]+", line)
            if len(words) <= 4 and any(word.isalpha() for word in words):
                name = line
                break

    for line in lines:
        if line.lower().startswith("skills") or "skills:" in line.lower():
            raw_skills = line.split(":", 1)[1] if ":" in line else line
            skills = [s.strip() for s in re.split(r",|\|", raw_skills) if s.strip()]
            break

    if not skills:
        keyword_skills = [
            "python", "java", "javascript", "typescript", "sql", "docker", "aws",
            "azure", "kubernetes", "git", "linux", "react", "node", "fastapi",
            "streamlit", "pandas", "numpy", "opencv", "pytorch", "tensorflow",
            "flask", "django", "mongodb", "postgresql", "mysql", "redis"
        ]
        found_skills = [skill for skill in keyword_skills if re.search(rf"\b{re.escape(skill)}\b", text, re.IGNORECASE)]
        skills = [skill.title() if skill.islower() else skill for skill in found_skills[:8]]

    for line in lines:
        if line.lower().startswith("education") or "education:" in line.lower():
            education_text = line.split(":", 1)[1].strip() if ":" in line else line
            education = [{
                "degree": education_text,
                "institution": "",
                "location": "",
                "start_date": "",
                "end_date": "",
                "grade": ""
            }]
            break

    for line in lines:
        if line.lower().startswith("projects") or "projects:" in line.lower():
            projects_text = line.split(":", 1)[1].strip() if ":" in line else line
            projects = [{
                "title": projects_text or "Project",
                "description": projects_text or "",
                "technologies": skills[:5]
            }]
            break

    if not summary:
        summary = " ".join(lines[:3]) if lines else ""

    score = 40
    if name:
        score += 10
    if email:
        score += 10
    if phone:
        score += 10
    if skills:
        score += 10
    if education:
        score += 10
    if projects:
        score += 10
    score = min(score, 100)

    return {
        "name": name,
        "email": email,
        "phone": phone,
        "github": "",
        "linkedin": "",
        "summary": summary,
        "skills": skills,
        "education": education,
        "projects": projects,
        "certifications": certifications,
        "achievements": achievements,
        "ats_score": score,
        "suggestions": [
            "Add measurable achievements to your experience section.",
            "Highlight your top technical skills with concrete examples.",
            "Include links to GitHub or LinkedIn for stronger credibility."
        ]
    }


def _as_str(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(_as_str(v) for v in value if v is not None)
    return str(value).strip()


def _as_str_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        # A model sometimes returns "Python, SQL" instead of a list.
        return [part.strip() for part in re.split(r",|\n", value) if part.strip()]
    if isinstance(value, (list, tuple)):
        return [s for s in (_as_str(v) for v in value) if s]
    return [_as_str(value)] if _as_str(value) else []


def _as_dict_list(value, keys, list_keys=()):
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    items = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        item = {key: _as_str(entry.get(key)) for key in keys}
        for key in list_keys:
            item[key] = _as_str_list(entry.get(key))
        items.append(item)
    return items


def _as_score(value):
    try:
        score = int(round(float(str(value).strip().rstrip("%").split("/")[0])))
    except (TypeError, ValueError):
        return 0
    return max(0, min(100, score))


def normalize_result(data):
    """Coerce a parsed resume into the exact types the UI expects."""
    return {
        "name": _as_str(data.get("name")),
        "email": _as_str(data.get("email")),
        "phone": _as_str(data.get("phone")),
        "github": _as_str(data.get("github")),
        "linkedin": _as_str(data.get("linkedin")),
        "summary": _as_str(data.get("summary")),
        "skills": _as_str_list(data.get("skills")),
        "education": _as_dict_list(
            data.get("education"),
            ("degree", "institution", "location", "start_date", "end_date", "grade"),
        ),
        "projects": _as_dict_list(
            data.get("projects"), ("title", "description"), list_keys=("technologies",)
        ),
        "certifications": _as_dict_list(data.get("certifications"), ("name", "issuer", "year")),
        "achievements": _as_str_list(data.get("achievements")),
        "ats_score": _as_score(data.get("ats_score")),
        "suggestions": _as_str_list(data.get("suggestions")),
    }


def analyze_resume(text):
    if not text or not text.strip():
        result = normalize_result(_fallback_parse_resume(""))
        result["_source"] = "fallback"
        result["_error"] = "No text could be extracted from the PDF"
        return result

    if model is not None:
        schema = {
            "name": "",
            "email": "",
            "phone": "",
            "github": "",
            "linkedin": "",
            "summary": "",
            "skills": [],
            "education": [{
                "degree": "",
                "institution": "",
                "location": "",
                "start_date": "",
                "end_date": "",
                "grade": ""
            }],
            "projects": [{
                "title": "",
                "description": "",
                "technologies": []
            }],
            "certifications": [{
                "name": "",
                "issuer": "",
                "year": ""
            }],
            "achievements": [],
            "ats_score": 0,
            "suggestions": []
        }

        prompt = f"""
Extract only the information defined in the JSON schema below.

Do not invent information.
Return exactly 3 suggestions.
Return ATS score between 0 and 100.
Return only technical and professional skills.
Do not include spoken languages inside skills.

Rules:
- Never return markdown.
- Never return explanations.
- Never wrap JSON inside ```json.
- If a field is missing return:
  "" for strings
  [] for lists

Return JSON exactly like this:

{json.dumps(schema, indent=2)}

ATS Score:
Give a score between 0 and 100 based on:
- Resume completeness
- Technical skills
- Education
- Projects
- Overall presentation

Suggestions:
Return exactly 3 suggestions to improve the resume.

Resume:

{text}
"""

        try:
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.2,
                    "response_mime_type": "application/json",
                },
            )
            response_text = (response.text or "").strip()
            response_text = response_text.replace("```json", "").replace("```", "").strip()
            data = json.loads(response_text)
            if not isinstance(data, dict):
                raise ValueError(f"Expected a JSON object, got {type(data).__name__}")
            result = normalize_result(data)
            result["_source"] = "gemini"
            return result
        except Exception as exc:
            logger.exception("Gemini analysis failed; using basic parser")
            result = normalize_result(_fallback_parse_resume(text))
            result["_source"] = "fallback"
            result["_error"] = f"{type(exc).__name__}: {exc}"
            return result

    result = normalize_result(_fallback_parse_resume(text))
    result["_source"] = "fallback"
    result["_error"] = "GEMINI_API_KEY is not set" if not GEMINI_API_KEY else "Gemini SDK is not installed"
    return result

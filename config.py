"""Runtime settings, read from environment variables (or a local .env file).

On Streamlit Community Cloud, top-level entries in the app's Secrets are
exposed as environment variables, so the same names work there.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _env_str(name, default=""):
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name, default):
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


GEMINI_API_KEY = _env_str("GEMINI_API_KEY")
GEMINI_MODEL = _env_str("GEMINI_MODEL", "gemini-2.5-flash")
# Used when the main model is rate limited or overloaded. Set to "" to disable.
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite").strip()
GEMINI_TIMEOUT_SECONDS = _env_int("GEMINI_TIMEOUT_SECONDS", 60)

# Upload and cost guards.
MAX_FILE_MB = _env_int("MAX_FILE_MB", 5)
MAX_PAGES = _env_int("MAX_PAGES", 10)
MAX_RESUME_CHARS = _env_int("MAX_RESUME_CHARS", 30000)
MAX_ANALYSES_PER_SESSION = _env_int("MAX_ANALYSES_PER_SESSION", 20)

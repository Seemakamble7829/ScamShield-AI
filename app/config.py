import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(ENV_PATH)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
)
GEMINI_REQUEST_TIMEOUT_MS = int(os.getenv("GEMINI_REQUEST_TIMEOUT_MS", "20000"))
GEMINI_RETRY_MAX_WAIT_SECONDS = float(
    os.getenv("GEMINI_RETRY_MAX_WAIT_SECONDS", "30")
)
CHROMA_PATH = BASE_DIR / "data" / "chroma"
_history_path = Path(
    os.getenv("SCAMSHIELD_HISTORY_DATABASE", "data/investigations.sqlite3")
)
HISTORY_DATABASE_PATH = (
    _history_path if _history_path.is_absolute() else BASE_DIR / _history_path
)
STORE_INVESTIGATION_INPUTS = os.getenv(
    "SCAMSHIELD_STORE_INVESTIGATION_INPUTS", "false"
).strip().lower() in {"1", "true", "yes"}
RETRIEVAL_MAX_DISTANCE = float(os.getenv("RETRIEVAL_MAX_DISTANCE", "0.75"))
MAX_CONTEXT_CHARACTERS = 8000
API_MAX_BODY_BYTES = int(os.getenv("SCAMSHIELD_API_MAX_BODY_BYTES", str(256 * 1024)))
API_RATE_LIMIT_REQUESTS = int(os.getenv("SCAMSHIELD_API_RATE_LIMIT_REQUESTS", "30"))
API_RATE_LIMIT_WINDOW_SECONDS = int(
    os.getenv("SCAMSHIELD_API_RATE_LIMIT_WINDOW_SECONDS", "60")
)
API_ALLOWED_ORIGINS = tuple(
    origin.strip()
    for origin in os.getenv(
        "SCAMSHIELD_API_ALLOWED_ORIGINS",
        "http://127.0.0.1:8501,http://localhost:8501",
    ).split(",")
    if origin.strip()
)
if "*" in API_ALLOWED_ORIGINS:
    raise ValueError("SCAMSHIELD_API_ALLOWED_ORIGINS cannot include '*'.")

if GEMINI_RETRY_MAX_WAIT_SECONDS < 0:
    raise ValueError("GEMINI_RETRY_MAX_WAIT_SECONDS cannot be negative.")
if API_MAX_BODY_BYTES <= 0:
    raise ValueError("SCAMSHIELD_API_MAX_BODY_BYTES must be greater than zero.")
if API_RATE_LIMIT_REQUESTS <= 0 or API_RATE_LIMIT_WINDOW_SECONDS <= 0:
    raise ValueError("API rate-limit requests and window must be greater than zero.")


def get_gemini_client():
    """Create a configured Gemini client or raise a clear setup error."""
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to the .env file before testing the API."
        )
    if GEMINI_REQUEST_TIMEOUT_MS <= 0:
        raise ValueError("GEMINI_REQUEST_TIMEOUT_MS must be greater than zero.")
    return genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=GEMINI_REQUEST_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

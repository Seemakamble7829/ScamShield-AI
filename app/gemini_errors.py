import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from google.genai.errors import APIError

from app.config import GEMINI_RETRY_MAX_WAIT_SECONDS

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(
        r"(?i)\b(api[_ -]?key|authorization|bearer)\s*[:=]\s*"
        r"['\"]?[^,\s'\"]+"
    ),
)
_RETRY_DELAY_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*s\s*$", re.IGNORECASE)


def safe_provider_message(message: object) -> str:
    """Keep useful provider diagnostics while redacting common credential forms."""
    text = str(message or "No provider message was supplied.")
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text[:1000]


def _retry_delay_seconds(error: APIError) -> float | None:
    """Extract a provider retry delay without relying on SDK internals."""
    for attribute in ("retry_after", "retry_after_seconds"):
        value = getattr(error, attribute, None)
        if value is not None:
            try:
                delay = float(value)
            except (TypeError, ValueError):
                continue
            if delay >= 0:
                return delay

    response_headers = getattr(getattr(error, "response", None), "headers", None)
    if response_headers is not None:
        retry_after = response_headers.get("Retry-After")
        if retry_after is not None:
            try:
                delay = float(retry_after)
            except (TypeError, ValueError):
                try:
                    retry_time = parsedate_to_datetime(str(retry_after))
                except (TypeError, ValueError, OverflowError):
                    retry_time = None
                if retry_time is not None:
                    if retry_time.tzinfo is None:
                        retry_time = retry_time.replace(tzinfo=timezone.utc)
                    delay = (retry_time - datetime.now(timezone.utc)).total_seconds()
                else:
                    delay = -1
            if delay >= 0:
                return delay

    details: Any = getattr(error, "details", None)
    if isinstance(details, dict):
        error_details = details.get("error")
        if isinstance(error_details, dict):
            details = error_details.get("details")
        else:
            details = details.get("details")
    if not isinstance(details, list):
        return None
    for detail in details:
        if not isinstance(detail, dict):
            continue
        retry_info = detail.get("retryInfo", detail)
        if not isinstance(retry_info, dict):
            continue
        raw_delay = retry_info.get("retryDelay", retry_info.get("retry_delay"))
        if isinstance(raw_delay, (int, float)):
            return max(0.0, float(raw_delay))
        if isinstance(raw_delay, str):
            match = _RETRY_DELAY_PATTERN.match(raw_delay)
            if match:
                return float(match.group(1))
    return None


class GeminiAPIError(RuntimeError):
    """A Gemini API error with safe, structured details for logs and API responses."""

    def __init__(self, error: APIError):
        self.http_status = error.code
        self.provider_status = error.status or "UNKNOWN"
        self.provider_message = safe_provider_message(error.message)
        self.retry_after_seconds = _retry_delay_seconds(error)
        super().__init__(
            f"Gemini returned HTTP {self.http_status} {self.provider_status}: "
            f"{self.provider_message}"
        )

    @property
    def retryable(self) -> bool:
        return self.http_status in {500, 502, 503, 504}

    @property
    def error_code(self) -> str:
        if self.http_status == 429:
            return (
                "gemini_quota_exhausted"
                if self.provider_status == "RESOURCE_EXHAUSTED"
                else "gemini_rate_limited"
            )
        if self.http_status in {401, 403}:
            return "gemini_authentication_failed"
        if self.http_status == 503:
            return "gemini_unavailable"
        if self.http_status == 504:
            return "gemini_upstream_timeout"
        return "gemini_upstream_error"

    @property
    def retry_delay_within_limit(self) -> float | None:
        delay = self.retry_after_seconds
        if delay is None or delay > GEMINI_RETRY_MAX_WAIT_SECONDS:
            return None
        return delay

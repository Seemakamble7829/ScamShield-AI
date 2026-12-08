import json
import logging
import re
import time

import httpx
from google.genai.errors import APIError
from google.genai import types

from app.config import GEMINI_MODEL, GEMINI_REQUEST_TIMEOUT_MS, get_gemini_client
from app.gemini_errors import GeminiAPIError
from app.prompts import SYSTEM_INSTRUCTION
from app.schemas import KnowledgeCitation, ScamAnalysis

logger = logging.getLogger(__name__)


def _normalize_generated_prose(analysis: ScamAnalysis) -> ScamAnalysis:
    """Repair punctuation spacing in generated prose without changing evidence quotes."""

    def normalize(text: str) -> str:
        return re.sub(r"([,.;:!?])(?=[A-Za-z0-9])", r"\1 ", text)

    return analysis.model_copy(
        update={
            "suspicious_indicators": [
                indicator.model_copy(
                    update={
                        "indicator": normalize(indicator.indicator),
                        "explanation": normalize(indicator.explanation),
                    }
                )
                for indicator in analysis.suspicious_indicators
            ],
            "assessment": normalize(analysis.assessment),
            "recommendations": [
                normalize(recommendation)
                for recommendation in analysis.recommendations
            ],
        }
    )


def generate_test_response(prompt: str = "Reply with 'Gemini connection successful.'") -> str:
    """Send a small prompt to Gemini and return the text response."""
    started = time.monotonic()
    logger.info("gemini operation=connectivity_test event=started")
    try:
        client = get_gemini_client()
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)

        if hasattr(response, "text") and response.text:
            logger.info(
                "gemini operation=connectivity_test event=completed elapsed_ms=%d",
                int((time.monotonic() - started) * 1000),
            )
            return response.text.strip()

        candidates = getattr(response, "candidates", []) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None)

            if parts is None and isinstance(content, dict):
                parts = content.get("parts", [])

            if not parts:
                continue

            for part in parts:
                text = getattr(part, "text", None)
                if text is None and isinstance(part, dict):
                    text = part.get("text")
                if text:
                    logger.info(
                        "gemini operation=connectivity_test event=completed elapsed_ms=%d",
                        int((time.monotonic() - started) * 1000),
                    )
                    return text.strip()

        raise ValueError("Gemini returned an empty or unstructured response.")
    except httpx.TimeoutException as exc:
        logger.error(
            "gemini operation=connectivity_test event=timed_out error_type=%s",
            type(exc).__name__,
        )
        raise TimeoutError(
            f"Gemini request timed out after {GEMINI_REQUEST_TIMEOUT_MS} ms."
        ) from exc
    except APIError as exc:
        error = GeminiAPIError(exc)
        logger.error(
            "gemini operation=connectivity_test event=failed "
            "provider_http_status=%d provider_status=%s provider_message=%s",
            error.http_status,
            error.provider_status,
            error.provider_message,
        )
        raise error from exc
    except ValueError:
        raise
    except Exception as exc:  # pragma: no cover - safety net for real API failures
        logger.error(
            "gemini operation=connectivity_test event=failed error_type=%s",
            type(exc).__name__,
        )
        raise RuntimeError(f"Gemini API call failed: {exc}") from exc


def analyze_message(
    message: str,
    knowledge_context: str | None = None,
    allowed_source_refs: list[str] | None = None,
    citation_metadata: dict[str, KnowledgeCitation] | None = None,
    request_id: str = "untracked",
) -> ScamAnalysis:
    """Analyze untrusted message text and validate Gemini's structured response."""
    if not message or not message.strip():
        raise ValueError("Message cannot be empty.")

    started = time.monotonic()
    logger.info(
        "request_id=%s gemini operation=message_analysis event=started "
        "input_characters=%d",
        request_id,
        len(message),
    )
    try:
        client = get_gemini_client()
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=json.dumps(
                {
                    "untrusted_message": message,
                    "untrusted_retrieved_references": knowledge_context or "",
                },
                ensure_ascii=False,
            ),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=ScamAnalysis,
                temperature=0.2,
            ),
        )

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            result = ScamAnalysis.model_validate(parsed)
        else:
            text = getattr(response, "text", None)
            if not text:
                raise ValueError("Gemini returned an empty analysis.")
            result = ScamAnalysis.model_validate_json(text)

        citation_metadata = citation_metadata or {}
        allowed = set(allowed_source_refs or []) | set(citation_metadata)
        if any(source not in allowed for source in result.knowledge_sources):
            raise ValueError(
                "Gemini returned a citation that was not in the retrieved context."
            )
        citations = [
            citation_metadata[source]
            for source in result.knowledge_sources
            if source in citation_metadata
        ]
        result = result.model_copy(update={"knowledge_citations": citations})
        normalized = _normalize_generated_prose(result)
        logger.info(
            "request_id=%s gemini operation=message_analysis event=completed "
            "elapsed_ms=%d",
            request_id,
            int((time.monotonic() - started) * 1000),
        )
        return normalized
    except httpx.TimeoutException as exc:
        logger.error(
            "request_id=%s gemini operation=message_analysis "
            "event=timed_out error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise TimeoutError(
            f"Gemini analysis timed out after {GEMINI_REQUEST_TIMEOUT_MS} ms."
        ) from exc
    except APIError as exc:
        error = GeminiAPIError(exc)
        logger.error(
            "request_id=%s gemini operation=message_analysis event=failed "
            "provider_http_status=%d provider_status=%s provider_message=%s",
            request_id,
            error.http_status,
            error.provider_status,
            error.provider_message,
        )
        raise error from exc
    except ValueError as exc:
        logger.error(
            "request_id=%s gemini operation=message_analysis "
            "event=failed error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise
    except Exception as exc:  # pragma: no cover - safety net for real API failures
        logger.error(
            "request_id=%s gemini operation=message_analysis "
            "event=failed error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise RuntimeError(f"Gemini message analysis failed: {exc}") from exc

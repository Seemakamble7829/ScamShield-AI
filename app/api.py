import logging
import math
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.agents import URLInvestigationAgent
from app.config import (
    API_ALLOWED_ORIGINS,
    API_MAX_BODY_BYTES,
    API_RATE_LIMIT_REQUESTS,
    API_RATE_LIMIT_WINDOW_SECONDS,
    RETRIEVAL_MAX_DISTANCE,
)
from app.gemini_errors import GeminiAPIError
from app.history import InvestigationHistoryStore
from app.offline_analysis import analyze_offline
from app.schemas import (
    HistoryDeleteResponse,
    InvestigationHistoryRecord,
    InvestigationReport,
    URLInvestigation,
)
from app.workflow import run_investigation

logger = logging.getLogger(__name__)
_rate_events: dict[str, deque[float]] = defaultdict(deque)

app = FastAPI(
    title="ScamShield AI API",
    description=(
        "Local development API for scam-message investigation. URL inspection is "
        "static: URLs are not resolved, opened, or sent to external reputation services."
    ),
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(API_ALLOWED_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Request-ID"],
)


class BodySizeLimitMiddleware:
    """Buffer and reject oversized request bodies before JSON parsing."""

    def __init__(self, application: ASGIApp, max_body_bytes: int):
        self.application = application
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.application(scope, receive, send)
            return

        request_headers = dict(scope.get("headers", []))
        content_length = request_headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = 0
            if declared_size > self.max_body_bytes:
                await self._reject(scope, receive, send, request_headers)
                return

        chunks: list[Message] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunks.append(message)
            if message["type"] == "http.request":
                size += len(message.get("body", b""))
                if size > self.max_body_bytes:
                    await self._reject(scope, receive, send, request_headers)
                    return
                if not message.get("more_body", False):
                    break

        chunk_index = 0

        async def replay_receive() -> Message:
            nonlocal chunk_index
            if chunk_index < len(chunks):
                message = chunks[chunk_index]
                chunk_index += 1
                return message
            return await receive()

        await self.application(scope, replay_receive, send)

    @staticmethod
    async def _reject(
        scope: Scope,
        receive: Receive,
        send: Send,
        request_headers: dict[bytes, bytes],
    ) -> None:
        request_id = _request_id(
            request_headers.get(b"x-request-id", b"").decode("latin-1")
        )
        response = JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={
                "detail": {
                    "code": "request_too_large",
                    "message": "Request body exceeds the configured size limit.",
                }
            },
            headers={"X-Request-ID": request_id},
        )
        await response(scope, receive, send)


app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=API_MAX_BODY_BYTES)


class InvestigationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=50_000)
    knowledge_enabled: bool = False
    top_k: int = Field(default=5, ge=1, le=20)
    max_distance: float = Field(default=RETRIEVAL_MAX_DISTANCE, ge=0, le=2)
    sources: list[str] | None = Field(default=None, max_length=20)

    @field_validator("message")
    @classmethod
    def message_must_contain_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot contain only whitespace.")
        return value

    @field_validator("sources")
    @classmethod
    def source_names_must_be_valid(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [source.strip() for source in value]
        if any(not source for source in cleaned):
            raise ValueError("Source names cannot be empty.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Source names must be unique.")
        return cleaned


class OfflineInvestigationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=50_000)

    @field_validator("message")
    @classmethod
    def message_must_contain_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot contain only whitespace.")
        return value


class URLInvestigationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=50_000)

    @field_validator("content")
    @classmethod
    def content_must_contain_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Content cannot contain only whitespace.")
        return value


class HealthResponse(BaseModel):
    status: str
    service: str


def _request_id(value: str | None) -> str:
    try:
        return str(uuid.UUID(value)) if value else str(uuid.uuid4())
    except (ValueError, AttributeError):
        return str(uuid.uuid4())


def _history_store() -> InvestigationHistoryStore:
    return InvestigationHistoryStore()


def _investigation_id(investigation_type: str, request_id: str) -> str:
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"scamshield:{investigation_type}:{request_id}",
        )
    )


def _record_failure(
    store: InvestigationHistoryStore,
    investigation_id: str,
    investigation_type: str,
    request_id: str,
    error: Exception,
) -> None:
    try:
        store.record_failure(
            investigation_id=investigation_id,
            investigation_type=investigation_type,
            request_id=request_id,
            error_type=type(error).__name__,
        )
    except Exception as history_error:
        logger.error(
            "request_id=%s history=failed event=failure_record_error error_type=%s",
            request_id,
            type(history_error).__name__,
        )


@app.middleware("http")
async def request_context_and_rate_limit(request: Request, call_next):
    request_id = _request_id(request.headers.get("x-request-id"))
    request.state.request_id = request_id

    if request.url.path.startswith("/api/v1/"):
        host = request.client.host if request.client else "unknown"
        now = time.monotonic()
        events = _rate_events[host]
        while events and now - events[0] >= API_RATE_LIMIT_WINDOW_SECONDS:
            events.popleft()
        if len(events) >= API_RATE_LIMIT_REQUESTS:
            retry_after = max(
                1,
                math.ceil(API_RATE_LIMIT_WINDOW_SECONDS - (now - events[0])),
            )
            response = JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "detail": {
                        "code": "api_rate_limited",
                        "message": "API request limit reached. Wait before trying again.",
                    }
                },
                headers={"Retry-After": str(retry_after)},
            )
        else:
            events.append(now)
            response = await call_next(request)
    else:
        response = await call_next(request)

    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    errors = [
        {
            "location": [str(part) for part in error.get("loc", ())],
            "message": error.get("msg", "Invalid request."),
            "type": error.get("type", "validation_error"),
        }
        for error in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "detail": {
                "code": "invalid_request",
                "message": "Request validation failed.",
                "errors": errors,
            }
        },
        headers={"X-Request-ID": request.state.request_id},
    )


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logger.error(
        "request_id=%s api=unhandled event=failed error_type=%s",
        request_id,
        type(exc).__name__,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": {
                "code": "internal_error",
                "message": "The API could not complete the request.",
                "request_id": request_id,
            }
        },
        headers={"X-Request-ID": request_id},
    )


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Report that the API process is responsive; does not call external services."""
    return HealthResponse(status="ok", service="scamshield-ai")


@app.post(
    "/api/v1/investigations",
    response_model=InvestigationReport,
    status_code=status.HTTP_200_OK,
    tags=["investigations"],
)
def create_investigation(
    payload: InvestigationRequest,
    request: Request,
    response: Response,
) -> InvestigationReport:
    """Run the Live AI agent graph and persist a validated completed report."""
    request_id = request.state.request_id
    investigation_id = _investigation_id("message", request_id)
    started = time.monotonic()
    existing = _history_store().get_completed(investigation_id)
    if existing is not None:
        response.headers["X-Investigation-ID"] = investigation_id
        logger.info(
            "request_id=%s investigation_id=%s api=investigation event=replayed",
            request_id,
            investigation_id,
        )
        return InvestigationReport.model_validate(existing.report_data)
    logger.info(
        "request_id=%s investigation_id=%s api=investigation event=received "
        "input_characters=%d",
        request_id,
        investigation_id,
        len(payload.message),
    )
    report = _run_investigation_request(
        payload,
        request_id,
        investigation_id,
        started,
    )
    return _save_completed_message_report(
        report,
        payload.message,
        "live_ai",
        investigation_id,
        request_id,
        response,
    )


@app.post(
    "/api/v1/offline-investigations",
    response_model=InvestigationReport,
    status_code=status.HTTP_200_OK,
    tags=["investigations"],
)
def create_offline_investigation(
    payload: OfflineInvestigationRequest,
    request: Request,
    response: Response,
) -> InvestigationReport:
    """Run local deterministic rules without invoking Gemini, RAG, or the AI graph."""
    request_id = request.state.request_id
    investigation_id = _investigation_id("offline_message", request_id)
    store = _history_store()
    existing = store.get_completed(investigation_id)
    if existing is not None:
        response.headers["X-Investigation-ID"] = investigation_id
        logger.info(
            "request_id=%s investigation_id=%s api=offline_investigation event=replayed",
            request_id,
            investigation_id,
        )
        return InvestigationReport.model_validate(existing.report_data)

    logger.info(
        "request_id=%s investigation_id=%s api=offline_investigation "
        "event=received input_characters=%d",
        request_id,
        investigation_id,
        len(payload.message),
    )
    started = time.monotonic()
    try:
        report = InvestigationReport.model_validate(analyze_offline(payload.message))
    except Exception as exc:
        _record_failure(store, investigation_id, "message", request_id, exc)
        logger.error(
            "request_id=%s investigation_id=%s api=offline_investigation "
            "event=failed error_type=%s",
            request_id,
            investigation_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "offline_investigation_failed",
                "message": "Local rule analysis could not complete.",
                "request_id": request_id,
            },
        ) from exc
    finally:
        logger.info(
            "request_id=%s investigation_id=%s api=offline_investigation "
            "event=response_returned elapsed_ms=%d",
            request_id,
            investigation_id,
            int((time.monotonic() - started) * 1000),
        )
    return _save_completed_message_report(
        report,
        payload.message,
        "offline_demo",
        investigation_id,
        request_id,
        response,
    )


def _save_completed_message_report(
    report: InvestigationReport,
    message: str,
    mode: Literal["live_ai", "offline_demo"],
    investigation_id: str,
    request_id: str,
    response: Response,
) -> InvestigationReport:
    timestamp = datetime.now(timezone.utc).isoformat()
    report = report.model_copy(
        update={
            "investigation_id": investigation_id,
            "timestamp": timestamp,
            "investigation_type": "message",
            "investigation_mode": mode,
            "status": "completed",
        }
    )
    try:
        _history_store().save_completed(
            investigation_id=investigation_id,
            timestamp=timestamp,
            investigation_type="message",
            investigation_mode=mode,
            submitted_content=message,
            risk_category=report.risk_level,
            risk_score=report.risk_score,
            scam_category=report.category,
            report_data=report.model_dump(mode="json"),
        )
    except Exception as exc:
        logger.error(
            "request_id=%s investigation_id=%s history=save event=failed "
            "error_type=%s",
            request_id,
            investigation_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "history_storage_unavailable",
                "message": "The investigation completed but could not be saved to local history.",
                "request_id": request_id,
            },
        ) from exc
    response.headers["X-Investigation-ID"] = investigation_id
    return report


def _run_investigation_request(
    request: InvestigationRequest,
    request_id: str,
    investigation_id: str,
    started: float,
) -> InvestigationReport:
    source_filter = None
    if request.sources:
        source_filter = (
            {"source": request.sources[0]}
            if len(request.sources) == 1
            else {"source": {"$in": request.sources}}
        )

    store = _history_store()
    try:
        result = run_investigation(
            request.message,
            knowledge_enabled=request.knowledge_enabled,
            top_k=request.top_k,
            max_distance=request.max_distance,
            source_filter=source_filter,
            request_id=request_id,
        )
        return InvestigationReport.model_validate(result)
    except TimeoutError as exc:
        _record_failure(store, investigation_id, "message", request_id, exc)
        logger.error(
            "request_id=%s investigation_id=%s api=investigation "
            "event=timed_out error_type=%s",
            request_id,
            investigation_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail={
                "code": "upstream_timeout",
                "message": str(exc),
                "request_id": request_id,
            },
        ) from exc
    except GeminiAPIError as exc:
        _record_failure(store, investigation_id, "message", request_id, exc)
        logger.error(
            "request_id=%s investigation_id=%s api=investigation "
            "event=gemini_failure provider_http_status=%d provider_status=%s",
            request_id,
            investigation_id,
            exc.http_status,
            exc.provider_status,
        )
        response_status = (
            status.HTTP_429_TOO_MANY_REQUESTS
            if exc.http_status == 429
            else status.HTTP_503_SERVICE_UNAVAILABLE
            if exc.http_status == 503
            else status.HTTP_504_GATEWAY_TIMEOUT
            if exc.http_status == 504
            else status.HTTP_502_BAD_GATEWAY
        )
        headers = {}
        if exc.retry_after_seconds is not None:
            headers["Retry-After"] = str(max(1, math.ceil(exc.retry_after_seconds)))
        raise HTTPException(
            status_code=response_status,
            detail={
                "code": exc.error_code,
                "message": str(exc),
                "request_id": request_id,
            },
            headers=headers,
        ) from exc
    except Exception as exc:
        _record_failure(store, investigation_id, "message", request_id, exc)
        logger.error(
            "request_id=%s investigation_id=%s api=investigation event=failed "
            "error_type=%s",
            request_id,
            investigation_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "code": "investigation_failed",
                "message": "Investigation failed while processing an AI or retrieval step.",
                "request_id": request_id,
            },
        ) from exc
    finally:
        logger.info(
            "request_id=%s investigation_id=%s api=investigation "
            "event=response_returned elapsed_ms=%d",
            request_id,
            investigation_id,
            int((time.monotonic() - started) * 1000),
        )


@app.post(
    "/api/v1/url-investigations",
    response_model=URLInvestigation,
    tags=["investigations"],
)
def investigate_urls(
    payload: URLInvestigationRequest,
    request: Request,
    response: Response,
) -> URLInvestigation:
    """Statically inspect URLs, then persist the completed result."""
    request_id = request.state.request_id
    investigation_id = _investigation_id("url", request_id)
    existing = _history_store().get_completed(investigation_id)
    if existing is not None:
        response.headers["X-Investigation-ID"] = investigation_id
        return URLInvestigation.model_validate(existing.report_data)
    try:
        result = URLInvestigationAgent().run(payload.content)
        result = URLInvestigation.model_validate(result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "invalid_url_input",
                "message": str(exc),
                "request_id": request_id,
            },
        ) from exc
    except Exception as exc:
        _record_failure(
            _history_store(),
            investigation_id,
            "url",
            request_id,
            exc,
        )
        logger.error(
            "request_id=%s investigation_id=%s api=url_investigation "
            "event=failed error_type=%s",
            request_id,
            investigation_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "code": "url_investigation_failed",
                "message": "Static URL investigation failed.",
                "request_id": request_id,
            },
        ) from exc

    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        _history_store().save_completed(
            investigation_id=investigation_id,
            timestamp=timestamp,
            investigation_type="url",
            investigation_mode="static_url",
            submitted_content=payload.content,
            risk_category=result.risk_level,
            risk_score=None,
            scam_category=None,
            report_data=result.model_dump(mode="json"),
        )
    except Exception as exc:
        logger.error(
            "request_id=%s investigation_id=%s history=save event=failed "
            "error_type=%s",
            request_id,
            investigation_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "history_storage_unavailable",
                "message": "The URL investigation completed but could not be saved to local history.",
                "request_id": request_id,
            },
        ) from exc
    response.headers["X-Investigation-ID"] = investigation_id
    return result


@app.get(
    "/api/v1/history",
    response_model=list[InvestigationHistoryRecord],
    tags=["history"],
)
def list_history(limit: int = 100, offset: int = 0) -> list[InvestigationHistoryRecord]:
    try:
        return _history_store().list_completed(limit=limit, offset=offset)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(
            "api=history event=list_failed error_type=%s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Investigation history is temporarily unavailable.",
        ) from exc


@app.get(
    "/api/v1/history/{investigation_id}",
    response_model=InvestigationHistoryRecord,
    tags=["history"],
)
def get_history(investigation_id: str) -> InvestigationHistoryRecord:
    try:
        record = _history_store().get_completed(investigation_id)
    except Exception as exc:
        logger.error(
            "api=history event=get_failed error_type=%s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Investigation history is temporarily unavailable.",
        ) from exc
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Completed investigation was not found.",
        )
    return record


@app.delete(
    "/api/v1/history/{investigation_id}",
    response_model=HistoryDeleteResponse,
    tags=["history"],
)
def delete_history(investigation_id: str) -> HistoryDeleteResponse:
    try:
        deleted = _history_store().delete_completed(investigation_id)
    except Exception as exc:
        logger.error(
            "api=history event=delete_failed error_type=%s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Investigation history is temporarily unavailable.",
        ) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Completed investigation was not found.",
        )
    return HistoryDeleteResponse(deleted=True)


@app.delete(
    "/api/v1/history",
    response_model=dict[str, int],
    tags=["history"],
)
def delete_all_history() -> dict[str, int]:
    try:
        deleted_count = _history_store().delete_all_completed()
    except Exception as exc:
        logger.error(
            "api=history event=delete_all_failed error_type=%s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Investigation history is temporarily unavailable.",
        ) from exc
    return {"deleted_count": deleted_count}

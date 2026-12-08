import os
import uuid
from typing import Any
from urllib.parse import quote

import httpx


class APIClientError(RuntimeError):
    """A bounded request to the ScamShield API failed."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        retry_after: str | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.retry_after = retry_after


class ScamShieldAPIClient:
    def __init__(
        self,
        base_url: str | None = None,
        connect_timeout: float | None = None,
        read_timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = (
            base_url or os.getenv("SCAMSHIELD_API_URL", "http://127.0.0.1:8000")
        ).rstrip("/")
        self.connect_timeout = (
            connect_timeout
            if connect_timeout is not None
            else float(os.getenv("SCAMSHIELD_API_CONNECT_TIMEOUT_SECONDS", "3"))
        )
        self.read_timeout = (
            read_timeout
            if read_timeout is not None
            else float(os.getenv("SCAMSHIELD_API_READ_TIMEOUT_SECONDS", "100"))
        )
        if self.connect_timeout <= 0 or self.read_timeout <= 0:
            raise ValueError("API connection and read timeouts must be positive.")
        self.transport = transport

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, int] | None = None,
        request_id: str | None = None,
    ) -> Any:
        timeout = httpx.Timeout(
            connect=self.connect_timeout,
            read=self.read_timeout,
            write=self.connect_timeout,
            pool=self.connect_timeout,
        )
        headers = {"X-Request-ID": request_id or str(uuid.uuid4())}
        try:
            with httpx.Client(timeout=timeout, transport=self.transport) as client:
                response = client.request(
                    method,
                    f"{self.base_url}{path}",
                    json=json_body,
                    params=params,
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise APIClientError(
                f"Request timed out while waiting for the API "
                f"(request {headers['X-Request-ID']}). Please retry."
            ) from exc
        except httpx.ConnectError as exc:
            raise APIClientError(
                "Could not connect to the ScamShield API. Start the API server "
                "and try again."
            ) from exc
        except httpx.HTTPError as exc:
            raise APIClientError(
                f"Could not complete the API request "
                f"(request {headers['X-Request-ID']}): {type(exc).__name__}."
            ) from exc

        if response.is_error:
            detail: Any = "The API could not complete the request."
            error_code = None
            request_id = response.headers.get("X-Request-ID", headers["X-Request-ID"])
            try:
                body = response.json()
            except ValueError:
                body = {}
            if isinstance(body, dict):
                detail = body.get("detail", detail)
            if isinstance(detail, dict):
                error_code = detail.get("code")
                message = detail.get("message", "The API could not complete the request.")
                detail_text = str(message)
            else:
                detail_text = str(detail)
            raise APIClientError(
                f"Request failed (HTTP {response.status_code}, request "
                f"{request_id}): {detail_text}",
                status_code=response.status_code,
                error_code=error_code,
                retry_after=response.headers.get("Retry-After"),
            )
        try:
            return response.json()
        except ValueError as exc:
            raise APIClientError("The API returned an invalid response.") from exc

    def create_investigation(
        self,
        message: str,
        knowledge_enabled: bool,
        top_k: int,
        max_distance: float,
        sources: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "message": message,
            "knowledge_enabled": knowledge_enabled,
            "top_k": top_k,
            "max_distance": max_distance,
        }
        if sources:
            payload["sources"] = sources
        result = self._request(
            "POST",
            "/api/v1/investigations",
            json_body=payload,
        )
        if not isinstance(result, dict):
            raise APIClientError("The API returned an invalid investigation report.")
        return result

    def create_offline_investigation(self, message: str) -> dict[str, Any]:
        result = self._request(
            "POST",
            "/api/v1/offline-investigations",
            json_body={"message": message},
        )
        if not isinstance(result, dict):
            raise APIClientError("The API returned an invalid offline investigation report.")
        return result

    def health_check(self) -> dict[str, Any]:
        result = self._request("GET", "/health")
        if not isinstance(result, dict):
            raise APIClientError("The API returned an invalid health response.")
        return result

    def create_url_investigation(self, content: str) -> dict[str, Any]:
        result = self._request(
            "POST",
            "/api/v1/url-investigations",
            json_body={"content": content},
        )
        if not isinstance(result, dict):
            raise APIClientError("The API returned an invalid URL investigation.")
        return result

    def list_history(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        result = self._request(
            "GET",
            "/api/v1/history",
            params={"limit": limit, "offset": offset},
        )
        if not isinstance(result, list):
            raise APIClientError("The API returned invalid investigation history.")
        return result

    def get_history(self, investigation_id: str) -> dict[str, Any]:
        result = self._request(
            "GET",
            f"/api/v1/history/{quote(investigation_id, safe='')}",
        )
        if not isinstance(result, dict):
            raise APIClientError("The API returned an invalid history record.")
        return result

    def delete_history(self, investigation_id: str) -> bool:
        result = self._request(
            "DELETE",
            f"/api/v1/history/{quote(investigation_id, safe='')}",
        )
        return isinstance(result, dict) and result.get("deleted") is True

    def delete_all_history(self) -> int:
        result = self._request("DELETE", "/api/v1/history")
        if not isinstance(result, dict) or not isinstance(
            result.get("deleted_count"), int
        ):
            raise APIClientError("The API returned an invalid history deletion response.")
        return result["deleted_count"]

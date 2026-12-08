import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from frontend.api_client import APIClientError, ScamShieldAPIClient


class APIClientTests(unittest.TestCase):
    def test_posts_investigation_with_request_id_and_separate_timeouts(self):
        captured = {}

        def respond(request):
            captured["request"] = request
            captured["timeouts"] = request.extensions["timeout"]
            return httpx.Response(
                200,
                json={
                    "risk_level": "Low",
                    "category": "unclear",
                    "summary": "Mock report",
                    "recommendations": [],
                },
            )

        client = ScamShieldAPIClient(
            connect_timeout=2.5,
            read_timeout=37,
            transport=httpx.MockTransport(respond),
        )
        result = client.create_investigation(
            "Private test message",
            knowledge_enabled=False,
            top_k=3,
            max_distance=0.6,
            sources=["guide.txt"],
        )

        self.assertEqual(result["summary"], "Mock report")
        self.assertEqual(
            json.loads(captured["request"].content),
            {
                "message": "Private test message",
                "knowledge_enabled": False,
                "top_k": 3,
                "max_distance": 0.6,
                "sources": ["guide.txt"],
            },
        )
        self.assertTrue(captured["request"].headers["x-request-id"])
        self.assertEqual(captured["timeouts"]["connect"], 2.5)
        self.assertEqual(captured["timeouts"]["read"], 37)

    def test_http_backend_error_is_reported_without_success_fallback(self):
        client = ScamShieldAPIClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    504,
                    json={"detail": "Gemini analysis timed out."},
                )
            )
        )

        with self.assertRaisesRegex(APIClientError, "Gemini analysis timed out"):
            client.create_investigation(
                "Message",
                knowledge_enabled=False,
                top_k=5,
                max_distance=0.75,
            )

    def test_quota_status_and_retry_information_are_preserved(self):
        client = ScamShieldAPIClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    429,
                    headers={"Retry-After": "45"},
                    json={
                        "detail": {
                            "code": "gemini_quota_exhausted",
                            "message": "Gemini returned HTTP 429 RESOURCE_EXHAUSTED.",
                        }
                    },
                )
            )
        )
        with self.assertRaises(APIClientError) as raised:
            client.create_investigation(
                "Message",
                knowledge_enabled=False,
                top_k=5,
                max_distance=0.75,
            )
        self.assertEqual(raised.exception.status_code, 429)
        self.assertEqual(raised.exception.error_code, "gemini_quota_exhausted")
        self.assertEqual(raised.exception.retry_after, "45")

    def test_history_and_health_client_methods_validate_responses(self):
        responses = {
            "/health": {"status": "ok", "service": "scamshield-ai"},
            "/api/v1/history": [],
            "/api/v1/history/record-1": {
                "investigation_id": "record-1",
                "status": "completed",
            },
            "/api/v1/history/record-1/delete": {"deleted": True},
            "/api/v1/history/delete-all": {"deleted_count": 2},
        }

        def respond(request):
            path = request.url.path
            if request.method == "GET" and path.endswith("/record-1"):
                key = "/api/v1/history/record-1"
            elif request.method == "DELETE" and path.endswith("/record-1"):
                key = "/api/v1/history/record-1/delete"
            elif request.method == "DELETE":
                key = "/api/v1/history/delete-all"
            else:
                key = path
            return httpx.Response(200, json=responses[key])

        client = ScamShieldAPIClient(transport=httpx.MockTransport(respond))
        self.assertEqual(client.health_check()["status"], "ok")
        self.assertEqual(client.list_history(), [])
        self.assertEqual(client.get_history("record-1")["status"], "completed")
        self.assertTrue(client.delete_history("record-1"))
        self.assertEqual(client.delete_all_history(), 2)

    def test_posts_static_url_investigation_without_ai_fallback(self):
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(
                200,
                json={
                    "analyzed_urls": ["https://example.invalid"],
                    "findings": [],
                    "risk_level": "Low",
                    "limitations": ["Static inspection only."],
                },
            )

        client = ScamShieldAPIClient(
            transport=httpx.MockTransport(respond)
        )
        result = client.create_url_investigation("https://example.invalid")
        self.assertEqual(result["risk_level"], "Low")
        self.assertEqual(requests[0].url.path, "/api/v1/url-investigations")
        self.assertEqual(
            json.loads(requests[0].content),
            {"content": "https://example.invalid"},
        )

    def test_offline_investigation_uses_separate_non_ai_endpoint(self):
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(
                200,
                json={
                    "investigation_mode": "offline_demo",
                    "risk_level": "Medium",
                    "category": "lottery_prize",
                    "summary": "OFFLINE DEMONSTRATION - RULE-BASED ANALYSIS.",
                },
            )

        client = ScamShieldAPIClient(transport=httpx.MockTransport(respond))
        result = client.create_offline_investigation("A prize message")
        self.assertEqual(result["investigation_mode"], "offline_demo")
        self.assertEqual(requests[0].url.path, "/api/v1/offline-investigations")
        self.assertEqual(
            json.loads(requests[0].content),
            {"message": "A prize message"},
        )

    def test_client_to_api_path_preserves_mocked_workflow_report(self):
        from fastapi.testclient import TestClient

        from app.api import app
        from app.history import InvestigationHistoryStore
        from app.schemas import InvestigationReport

        report = InvestigationReport(
            risk_level="High",
            category="phishing",
            summary="Mocked investigation result.",
            recommendations=["Verify through a trusted channel."],
        )
        test_client = TestClient(app)

        def forward(request):
            response = test_client.request(
                request.method,
                str(request.url),
                content=request.content,
                headers=dict(request.headers),
            )
            return httpx.Response(
                response.status_code,
                headers={"content-type": response.headers["content-type"]},
                content=response.content,
                request=request,
            )

        client = ScamShieldAPIClient(transport=httpx.MockTransport(forward))
        with tempfile.TemporaryDirectory() as temp_dir:
            history_store = InvestigationHistoryStore(
                Path(temp_dir) / "history.sqlite3"
            )
            with (
                patch("app.api.run_investigation", return_value=report) as workflow,
                patch("app.api._history_store", return_value=history_store),
            ):
                result = client.create_investigation(
                    "Mocked request",
                    knowledge_enabled=False,
                    top_k=5,
                    max_distance=0.75,
                )

        self.assertEqual(result["summary"], report.summary)
        self.assertEqual(result["risk_level"], "High")
        self.assertTrue(workflow.call_args.kwargs["request_id"])
        self.assertEqual(workflow.call_args.args[0], "Mocked request")

    def test_read_timeout_is_reported_as_failure(self):
        def timeout(_request):
            raise httpx.ReadTimeout("mock timeout")

        client = ScamShieldAPIClient(transport=httpx.MockTransport(timeout))
        with self.assertRaisesRegex(APIClientError, "timed out while waiting"):
            client.create_investigation(
                "Message",
                knowledge_enabled=False,
                top_k=5,
                max_distance=0.75,
            )

    def test_nonpositive_timeouts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            ScamShieldAPIClient(connect_timeout=0)


if __name__ == "__main__":
    unittest.main()

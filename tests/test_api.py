import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from google.genai.errors import ClientError, ServerError

from app.api import app
from app.gemini_errors import GeminiAPIError
from app.history import InvestigationHistoryStore
from app.schemas import InvestigationReport, URLInvestigation


class ScamShieldAPITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = InvestigationHistoryStore(
            Path(self.temp_dir.name) / "history.sqlite3"
        )
        self.store_patch = patch("app.api._history_store", return_value=self.store)
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)
        app_module = __import__("app.api", fromlist=["_rate_events"])
        app_module._rate_events.clear()

    def test_health_endpoint_is_local_and_does_not_call_ai(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "service": "scamshield-ai"})

    def test_investigation_endpoint_validates_request_and_returns_report(self):
        report = InvestigationReport(
            risk_level="High",
            category="phishing",
            summary="High-risk phishing assessment.",
            recommendations=["Do not click the link."],
        )
        with patch("app.api.run_investigation", return_value=report) as run:
            response = self.client.post(
                "/api/v1/investigations",
                json={
                    "message": "A suspicious message",
                    "knowledge_enabled": True,
                    "top_k": 3,
                    "max_distance": 0.6,
                    "sources": ["guide.txt"],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["risk_level"], "High")
        self.assertEqual(response.json()["status"], "completed")
        self.assertTrue(response.json()["investigation_id"])
        self.assertEqual(len(self.store.list_completed()), 1)
        self.assertEqual(response.json()["investigation_mode"], "live_ai")
        self.assertEqual(
            run.call_args.args,
            ("A suspicious message",),
        )
        self.assertEqual(
            {
                key: value
                for key, value in run.call_args.kwargs.items()
                if key != "request_id"
            },
            dict(
                knowledge_enabled=True,
                top_k=3,
                max_distance=0.6,
                source_filter={"source": "guide.txt"},
            ),
        )
        self.assertEqual(
            response.headers["X-Request-ID"],
            run.call_args.kwargs["request_id"],
        )

    def test_investigation_endpoint_accepts_multiple_source_filters(self):
        report = InvestigationReport(
            risk_level="Low",
            category="unclear",
            summary="No clear signal.",
        )
        with patch("app.api.run_investigation", return_value=report) as run:
            response = self.client.post(
                "/api/v1/investigations",
                json={
                    "message": "A message",
                    "knowledge_enabled": True,
                    "sources": ["one.txt", "two.txt"],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            run.call_args.kwargs["source_filter"],
            {"source": {"$in": ["one.txt", "two.txt"]}},
        )

    def test_investigation_rejects_invalid_inputs_before_running_agents(self):
        invalid_requests = [
            {"message": "   "},
            {"message": "message", "top_k": 0},
            {"message": "message", "top_k": 21},
            {"message": "message", "max_distance": 2.1},
            {"message": "message", "sources": ["  "]},
            {"message": "message", "sources": ["same.txt", "same.txt"]},
            {"message": "message", "unexpected": True},
        ]
        with patch("app.api.run_investigation") as run:
            for body in invalid_requests:
                with self.subTest(body=body):
                    response = self.client.post("/api/v1/investigations", json=body)
                    self.assertEqual(response.status_code, 422)
            run.assert_not_called()

    def test_investigation_service_error_is_logged_and_sanitized(self):
        with patch(
            "app.api.run_investigation",
            side_effect=RuntimeError("private upstream diagnostic"),
        ):
            with self.assertLogs("app.api", level="ERROR"):
                response = self.client.post(
                    "/api/v1/investigations",
                    json={"message": "A message"},
                )

        self.assertEqual(response.status_code, 502)
        self.assertNotIn("private upstream diagnostic", response.text)
        self.assertEqual(self.store.list_completed(), [])

    def test_investigation_timeout_returns_gateway_timeout(self):
        with patch(
            "app.api.run_investigation",
            side_effect=TimeoutError("Gemini timed out"),
        ):
            with self.assertLogs("app.api", level="ERROR"):
                response = self.client.post(
                    "/api/v1/investigations",
                    json={"message": "A message"},
                )

        self.assertEqual(response.status_code, 504)
        self.assertIn("Gemini timed out", response.json()["detail"]["message"])

    def test_gemini_client_error_exposes_provider_diagnostic_without_secret(self):
        secret_like_key = "AIza" + "A" * 35
        provider_error = GeminiAPIError(
            ClientError(
                400,
                {
                    "error": {
                        "code": 400,
                        "status": "INVALID_ARGUMENT",
                        "message": f"Model unavailable; key={secret_like_key}",
                    }
                },
            )
        )
        with patch("app.api.run_investigation", side_effect=provider_error):
            with self.assertLogs("app.api", level="ERROR"):
                response = self.client.post(
                    "/api/v1/investigations",
                    json={"message": "A message"},
                )

        self.assertEqual(response.status_code, 502)
        self.assertIn("INVALID_ARGUMENT", response.json()["detail"]["message"])
        self.assertIn("Model unavailable", response.json()["detail"]["message"])
        self.assertNotIn(secret_like_key, response.text)

    def test_quota_and_provider_failures_have_distinct_http_statuses(self):
        failures = [
            (
                ClientError(
                    429,
                    {
                        "error": {
                            "code": 429,
                            "status": "RESOURCE_EXHAUSTED",
                            "message": "Quota exceeded.",
                        }
                    },
                ),
                429,
                "gemini_quota_exhausted",
            ),
            (
                ClientError(
                    401,
                    {
                        "error": {
                            "code": 401,
                            "status": "UNAUTHENTICATED",
                            "message": "Invalid credential.",
                        }
                    },
                ),
                502,
                "gemini_authentication_failed",
            ),
            (
                ClientError(
                    403,
                    {
                        "error": {
                            "code": 403,
                            "status": "PERMISSION_DENIED",
                            "message": "Permission denied.",
                        }
                    },
                ),
                502,
                "gemini_authentication_failed",
            ),
            (
                ServerError(
                    503,
                    {
                        "error": {
                            "code": 503,
                            "status": "UNAVAILABLE",
                            "message": "Temporarily unavailable.",
                        }
                    },
                ),
                503,
                "gemini_unavailable",
            ),
            (
                ServerError(
                    504,
                    {
                        "error": {
                            "code": 504,
                            "status": "DEADLINE_EXCEEDED",
                            "message": "Deadline expired before operation could complete.",
                        }
                    },
                ),
                504,
                "gemini_upstream_timeout",
            ),
        ]
        for error, expected_status, expected_code in failures:
            with self.subTest(expected_code=expected_code):
                provider_error = GeminiAPIError(error)
                with patch(
                    "app.api.run_investigation",
                    side_effect=provider_error,
                ):
                    response = self.client.post(
                        "/api/v1/investigations",
                        json={"message": "A message"},
                    )
                self.assertEqual(response.status_code, expected_status)
                self.assertEqual(
                    response.json()["detail"]["code"],
                    expected_code,
                )
                self.assertEqual(len(self.store.list_completed()), 0)

    def test_provider_retry_delay_is_returned_to_the_dashboard(self):
        error = ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Quota exceeded.",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "45s",
                        }
                    ],
                }
            },
        )
        with patch("app.api.run_investigation", side_effect=GeminiAPIError(error)):
            response = self.client.post(
                "/api/v1/investigations",
                json={"message": "A message"},
            )
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["Retry-After"], "45")

    def test_url_endpoint_runs_static_inspection(self):
        result = URLInvestigation(
            analyzed_urls=["http://example.invalid"],
            risk_level="Medium",
        )
        with patch("app.api.URLInvestigationAgent.run", return_value=result) as run:
            response = self.client.post(
                "/api/v1/url-investigations",
                json={"content": "http://example.invalid"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["risk_level"], "Medium")
        run.assert_called_once_with("http://example.invalid")
        records = self.store.list_completed()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].investigation_type, "url")
        self.assertEqual(records[0].risk_category, "Medium")

    def test_url_endpoint_rejects_whitespace_and_oversized_input(self):
        self.assertEqual(
            self.client.post(
                "/api/v1/url-investigations",
                json={"content": "   "},
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/api/v1/url-investigations",
                json={"content": "x" * 50_001},
            ).status_code,
            422,
        )

    def test_openapi_documents_expected_routes(self):
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        paths = response.json()["paths"]
        self.assertIn("/health", paths)
        self.assertIn("/api/v1/investigations", paths)
        self.assertIn("/api/v1/url-investigations", paths)
        self.assertIn("/api/v1/history", paths)

    def test_history_can_be_retrieved_and_deleted(self):
        report = InvestigationReport(
            risk_level="Medium",
            category="shopping",
            summary="Mocked shopping risk assessment.",
            recommendations=["Verify the seller independently."],
        )
        with patch("app.api.run_investigation", return_value=report):
            created = self.client.post(
                "/api/v1/investigations",
                json={"message": "A test message"},
            )
        investigation_id = created.json()["investigation_id"]

        listing = self.client.get("/api/v1/history")
        retrieved = self.client.get(f"/api/v1/history/{investigation_id}")
        deleted = self.client.delete(f"/api/v1/history/{investigation_id}")

        self.assertEqual(listing.status_code, 200)
        self.assertEqual(len(listing.json()), 1)
        self.assertIsNone(listing.json()[0]["submitted_content"])
        self.assertEqual(retrieved.json()["investigation_id"], investigation_id)
        self.assertEqual(deleted.json(), {"deleted": True})
        self.assertEqual(
            self.client.get(f"/api/v1/history/{investigation_id}").status_code,
            404,
        )

    def test_history_delete_all_removes_only_completed_history(self):
        report = InvestigationReport(
            risk_level="Low",
            category="unclear",
            summary="No clear signal.",
        )
        with patch("app.api.run_investigation", return_value=report):
            for message in ("first", "second"):
                self.client.post(
                    "/api/v1/investigations",
                    json={"message": message},
                )
        result = self.client.delete("/api/v1/history")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["deleted_count"], 2)
        self.assertEqual(self.client.get("/api/v1/history").json(), [])

    def test_failed_investigation_is_separate_from_completed_history(self):
        with patch(
            "app.api.run_investigation",
            side_effect=RuntimeError("private diagnostic"),
        ):
            response = self.client.post(
                "/api/v1/investigations",
                json={"message": "A message"},
            )
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.store.list_completed(), [])
        with self.store._connection() as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM investigation_failures"
            ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_invalid_workflow_result_is_not_saved_as_completed(self):
        with patch(
            "app.api.run_investigation",
            return_value={"risk_level": "certain", "summary": "invalid"},
        ):
            response = self.client.post(
                "/api/v1/investigations",
                json={"message": "A message"},
            )
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.store.list_completed(), [])
        with self.store._connection() as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM investigation_failures"
            ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_rate_limit_returns_429_and_retry_after(self):
        import app.api as api_module

        with (
            patch.object(api_module, "API_RATE_LIMIT_REQUESTS", 1),
            patch.object(api_module, "API_RATE_LIMIT_WINDOW_SECONDS", 60),
        ):
            first = self.client.get("/api/v1/history")
            second = self.client.get("/api/v1/history")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 429)
        self.assertEqual(second.json()["detail"]["code"], "api_rate_limited")
        self.assertTrue(second.headers.get("Retry-After"))

    def test_cors_is_restricted_to_configured_local_dashboard_origins(self):
        allowed = self.client.options(
            "/api/v1/history",
            headers={
                "Origin": "http://127.0.0.1:8501",
                "Access-Control-Request-Method": "GET",
            },
        )
        denied = self.client.options(
            "/api/v1/history",
            headers={
                "Origin": "https://example.invalid",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(
            allowed.headers.get("access-control-allow-origin"),
            "http://127.0.0.1:8501",
        )
        self.assertIsNone(denied.headers.get("access-control-allow-origin"))

    def test_oversized_http_body_is_rejected(self):
        response = self.client.post(
            "/api/v1/investigations",
            json={"message": "x" * (256 * 1024)},
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["detail"]["code"], "request_too_large")

    def test_validation_errors_do_not_echo_submitted_message(self):
        secret_text = "private-user-content"
        response = self.client.post(
            "/api/v1/investigations",
            json={"message": secret_text, "unexpected": True},
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn(secret_text, response.text)

    def test_repeated_request_id_replays_saved_result_without_duplicate_run(self):
        report = InvestigationReport(
            risk_level="Low",
            category="unclear",
            summary="Mocked idempotent result.",
        )
        headers = {"X-Request-ID": "d51a77fd-9756-43a8-8085-6d3d8b718dc2"}
        with patch("app.api.run_investigation", return_value=report) as run:
            first = self.client.post(
                "/api/v1/investigations",
                json={"message": "A message"},
                headers=headers,
            )
            replay = self.client.post(
                "/api/v1/investigations",
                json={"message": "A message"},
                headers=headers,
            )
        self.assertEqual(first.json(), replay.json())
        run.assert_called_once()
        self.assertEqual(len(self.store.list_completed()), 1)

    def test_offline_demo_uses_separate_local_only_route(self):
        body = {
            "message": (
                "Urgent! Pay the registration fee today to claim your lottery prize. "
                "Share your OTP at http://bit.ly/claim"
            )
        }
        with (
            patch("app.api.run_investigation") as live_workflow,
            patch("app.agents.analyze_message") as gemini_analysis,
            patch("app.agents.KnowledgeBase") as knowledge_base,
            patch("app.knowledge_base.get_gemini_client") as gemini_client,
        ):
            response = self.client.post(
                "/api/v1/offline-investigations",
                json=body,
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["investigation_mode"], "offline_demo")
        self.assertEqual(result["status"], "completed")
        self.assertGreater(result["risk_score"], 0)
        self.assertEqual(result["knowledge_citations"], [])
        self.assertTrue(result["risk_contributions"])
        self.assertTrue(
            all(
                item["points"] > 0 and item["evidence_quotes"]
                for item in result["risk_contributions"]
            )
        )
        self.assertEqual(len(result["url_transport_warnings"]), 1)
        self.assertIn("OFFLINE DEMONSTRATION", result["summary"])
        self.assertTrue(result["analyzed_urls"])
        agent_names = {
            execution["agent_name"] for execution in result["executed_agents"]
        }
        self.assertIn("offline_rule_analysis", agent_names)
        self.assertNotIn("message_analysis", agent_names)
        self.assertNotIn("rag_knowledge", agent_names)
        live_workflow.assert_not_called()
        gemini_analysis.assert_not_called()
        knowledge_base.assert_not_called()
        gemini_client.assert_not_called()
        saved = self.store.get_completed(result["investigation_id"])
        self.assertEqual(saved.investigation_mode, "offline_demo")
        self.assertIsNone(saved.submitted_content)

    def test_live_endpoint_rejects_offline_mode_selector(self):
        with patch("app.api.run_investigation") as run:
            response = self.client.post(
                "/api/v1/investigations",
                json={"message": "A message", "mode": "offline_demo"},
            )
        self.assertEqual(response.status_code, 422)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()

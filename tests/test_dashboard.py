import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.schemas import InvestigationReport
from frontend.api_client import APIClientError
from dashboard import (
    _get_knowledge_base_status,
    _report_category_label,
    _risk_color,
    _run_analysis,
)


class DashboardTests(unittest.TestCase):
    def test_dashboard_renders_without_external_calls(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
        with (
            patch(
                "frontend.api_client.ScamShieldAPIClient.health_check",
                return_value={"status": "ok", "service": "mock"},
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.list_history",
                return_value=[],
            ),
        ):
            result = AppTest.from_file(str(dashboard_path)).run(timeout=10)

        self.assertEqual(len(result.exception), 0)
        self.assertEqual(
            [tab.label for tab in result.tabs],
            [
                "Dashboard",
                "Message Investigation",
                "URL Investigation",
                "Knowledge Base",
                "History",
                "Analytics",
            ],
        )

    def test_history_tab_renders_session_metrics_and_report(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
        with (
            patch(
                "frontend.api_client.ScamShieldAPIClient.health_check",
                return_value={"status": "ok", "service": "mock"},
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.list_history",
                return_value=[],
            ),
        ):
            result = AppTest.from_file(str(dashboard_path)).run(timeout=10)
        report = InvestigationReport(
            risk_level="High",
            category="phishing",
            summary="Urgent request includes suspicious indicators.",
            recommendations=["Verify using a trusted channel."],
        )
        result.session_state["investigation_history"] = [
            {
                "message": "A message",
                "risk_level": "High",
                "category": "phishing",
                "summary": report.summary,
                "report": report,
            }
        ]
        with patch(
            "frontend.api_client.ScamShieldAPIClient.list_history",
            return_value=[],
        ):
            result.run()

        self.assertEqual(len(result.exception), 0)
        self.assertTrue(any(metric.label == "Investigations" for metric in result.metric))

    def test_dashboard_and_analytics_show_empty_database_state(self):
        with patch(
            "frontend.api_client.ScamShieldAPIClient.list_history",
            return_value=[],
        ):
            result = AppTest.from_string(
                "import dashboard\n"
                "dashboard._init_state()\n"
                "dashboard._render_history_tab(analytics_only=True)\n"
            ).run(timeout=10)

        self.assertEqual(len(result.exception), 0)
        self.assertTrue(
            any(metric.label == "Investigations" for metric in result.metric)
        )
        self.assertTrue(
            any(
                "No completed investigations yet" in item.value
                for item in result.info
            )
        )

    def test_dashboard_analytics_use_real_history_records(self):
        records = [
            {
                "investigation_id": "record-high",
                "timestamp": "2026-10-31T12:00:00+00:00",
                "investigation_type": "message",
                "investigation_mode": "offline_demo",
                "risk_category": "High",
                "risk_score": 70,
                "scam_category": "phishing",
                "status": "completed",
                "report_data": None,
            },
            {
                "investigation_id": "record-low",
                "timestamp": "2026-11-01T12:00:00+00:00",
                "investigation_type": "url",
                "investigation_mode": "static_url",
                "risk_category": "Low",
                "risk_score": None,
                "scam_category": None,
                "status": "completed",
                "report_data": None,
            },
        ]
        with (
            patch(
                "frontend.api_client.ScamShieldAPIClient.list_history",
                return_value=records,
            ),
        ):
            result = AppTest.from_string(
                "import dashboard\n"
                "dashboard._init_state()\n"
                "dashboard._render_history_tab(analytics_only=True)\n"
            ).run(timeout=10)

        self.assertEqual(len(result.exception), 0)
        metric_labels = {metric.label for metric in result.metric}
        self.assertTrue(
            {"Investigations", "High risk", "Medium risk", "Low risk"}
            <= metric_labels
        )
        section_labels = {item.value for item in result.markdown}
        self.assertTrue(
            {
                "**Scam category distribution**",
                "**Investigation mode distribution**",
                "**Investigation trend**",
            }
            <= section_labels
        )

    def test_knowledge_status_counts_all_chunks_per_source(self):
        with patch("dashboard.KnowledgeBase") as collection:
            collection.return_value.collection.count.return_value = 12
            collection.return_value.collection.get.return_value = {
                "metadatas": [
                    {"source": "guide.txt"} for _ in range(10)
                ] + [{"source": "policy.pdf"} for _ in range(2)]
            }

            count, sources = _get_knowledge_base_status()

        self.assertEqual(count, 12)
        self.assertEqual(sources, {"guide.txt": 10, "policy.pdf": 2})
        collection.return_value.collection.get.assert_called_once_with(
            include=["metadatas"],
            limit=12,
        )
        collection.return_value.close.assert_called_once()

    def test_risk_colors_have_neutral_fallback(self):
        self.assertEqual(_risk_color("High"), "#ef6475")
        self.assertEqual(_risk_color("unknown"), "#94a3b8")

    def test_report_category_labels_include_evidence_based_context(self):
        job_report = InvestigationReport(
            risk_level="High",
            category="job_offer",
            summary="Mock.",
            suspicious_indicators=[
                {
                    "indicator": "Upfront registration or processing fee",
                    "evidence_quote": "registration fee",
                    "explanation": "Mock.",
                    "basis": "observed",
                }
            ],
        )
        prize_report = InvestigationReport(
            risk_level="Medium",
            category="lottery_prize",
            summary="Mock.",
        )

        self.assertEqual(
            _report_category_label(job_report),
            "Potential Fake Job / Advance Payment Scam",
        )
        self.assertEqual(_report_category_label(prize_report), "Lottery / Prize Scam")

    def test_analysis_helper_sends_settings_to_api_and_validates_report(self):
        report = InvestigationReport(
            risk_level="Low",
            category="unclear",
            summary="No clear signal.",
        )
        with patch(
            "dashboard.ScamShieldAPIClient.create_investigation",
            return_value=report.model_dump(mode="json"),
        ) as run:
            result = _run_analysis(
                "Message",
                knowledge_enabled=True,
                top_k=3,
                max_distance=0.6,
                sources=["guide.txt", "extra.pdf"],
            )

        self.assertEqual(result, report)
        run.assert_called_once_with(
            message="Message",
            knowledge_enabled=True,
            top_k=3,
            max_distance=0.6,
            sources=["guide.txt", "extra.pdf"],
        )

    def test_rag_is_not_sent_without_an_explicit_source_selection(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
        with (
            patch(
                "frontend.api_client.ScamShieldAPIClient.health_check",
                return_value={"status": "ok", "service": "mock"},
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.list_history",
                return_value=[],
            ),
            patch(
                "dashboard._get_knowledge_base_status",
                return_value=(2, {"personal.pdf": 1, "security-guide.txt": 1}),
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.create_investigation"
            ) as request,
        ):
            result = AppTest.from_file(str(dashboard_path)).run(timeout=10)
            next(
                checkbox for checkbox in result.checkbox
                if checkbox.label == "Use the cybersecurity knowledge base"
            ).set_value(True)
            result.text_area[0].set_value("Review this message")
            result.form_submit_button[0].click()
            result.run(timeout=10)

        self.assertEqual(len(result.exception), 0)
        self.assertTrue(
            any("Choose at least one verified cybersecurity source" in error.value
                for error in result.error),
            msg=f"Errors: {[error.value for error in result.error]}; "
                f"warnings: {[warning.value for warning in result.warning]}",
        )
        request.assert_not_called()

    def test_api_failure_is_visible_and_streamlit_run_finishes(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
        with patch(
            "dashboard.ScamShieldAPIClient.create_investigation",
            side_effect=APIClientError("Gemini analysis timed out."),
        ), patch(
            "frontend.api_client.ScamShieldAPIClient.health_check",
            return_value={"status": "ok", "service": "mock"},
        ), patch(
            "frontend.api_client.ScamShieldAPIClient.list_history",
            return_value=[],
        ):
            result = AppTest.from_file(str(dashboard_path)).run()
            result.text_area[0].set_value("A suspicious message")
            result.button[0].click()
            result.run()

        self.assertEqual(len(result.exception), 0)
        self.assertTrue(
            any("Gemini analysis timed out." in item.value for item in result.error)
        )

    def test_quota_failure_displays_quota_warning_and_stops_cleanly(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
        with (
            patch(
                "frontend.api_client.ScamShieldAPIClient.create_investigation",
                side_effect=APIClientError(
                    "Gemini quota exhausted",
                    status_code=429,
                    error_code="gemini_quota_exhausted",
                    retry_after="60",
                ),
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.health_check",
                return_value={"status": "ok", "service": "mock"},
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.list_history",
                return_value=[],
            ),
        ):
            result = AppTest.from_file(str(dashboard_path)).run()
            result.text_area[0].set_value("A suspicious message")
            result.button[0].click()
            result.run()

        self.assertEqual(len(result.exception), 0)
        self.assertTrue(
            any("Gemini quota is exhausted" in item.value for item in result.warning)
        )
        self.assertFalse(any("Investigation completed." in item.value for item in result.success))

    def test_gemini_deadline_error_displays_timeout_warning(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
        with (
            patch(
                "frontend.api_client.ScamShieldAPIClient.create_investigation",
                side_effect=APIClientError(
                    "Gemini request exceeded its deadline.",
                    status_code=504,
                    error_code="gemini_upstream_timeout",
                ),
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.health_check",
                return_value={"status": "ok", "service": "mock"},
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.list_history",
                return_value=[],
            ),
        ):
            result = AppTest.from_file(str(dashboard_path)).run()
            result.text_area[0].set_value("A suspicious message")
            result.button[0].click()
            result.run()

        self.assertEqual(len(result.exception), 0)
        self.assertTrue(
            any(
                "Gemini did not finish the request before its deadline"
                in item.value
                for item in result.warning
            )
        )
        self.assertFalse(
            any("Investigation completed." in item.value for item in result.success)
        )

    def test_completed_report_exposes_a_download_button(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
        report = InvestigationReport(
            investigation_id="report-1",
            risk_level="High",
            category="phishing",
            summary="Mocked report data.",
            recommendations=["Verify independently."],
        )
        with (
            patch(
                "frontend.api_client.ScamShieldAPIClient.health_check",
                return_value={"status": "ok", "service": "mock"},
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.list_history",
                return_value=[],
            ),
        ):
            result = AppTest.from_file(str(dashboard_path)).run()
            result.session_state["latest_reports_by_mode"] = {"live_ai": report}
            result.run()

        self.assertEqual(len(result.exception), 0)
        self.assertTrue(
            any(
                button.label == "Download investigation report"
                for button in result.download_button
            )
        )

    def test_offline_mode_is_explicit_and_never_uses_live_api(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
        with (
            patch(
                "frontend.api_client.ScamShieldAPIClient.health_check",
                return_value={"status": "ok", "service": "mock"},
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.list_history",
                return_value=[],
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.create_offline_investigation",
                return_value=InvestigationReport(
                    investigation_mode="offline_demo",
                    risk_level="High",
                    category="phishing",
                    risk_score=70,
                    summary="OFFLINE DEMONSTRATION - RULE-BASED ANALYSIS.",
                    assessment="A local rule matched a request for a verification code.",
                    risk_contributions=[
                        {
                            "rule": "Request for an OTP or verification code",
                            "points": 30,
                            "evidence_quotes": ["Please share your OTP."],
                            "explanation": "Verification codes should not be shared.",
                        }
                    ],
                    url_transport_warnings=[
                        {
                            "indicator": "URL does not use HTTPS",
                            "evidence_quote": "http://example.invalid",
                            "explanation": (
                                "HTTP does not protect the connection in transit; "
                                "this is not proof of a scam."
                            ),
                            "severity": "Medium",
                        }
                    ],
                ).model_dump(mode="json"),
            ) as request,
        ):
            result = AppTest.from_file(str(dashboard_path)).run()
            mode_radio = next(
                widget for widget in result.radio
                if widget.label == "Investigation mode"
            )
            mode_radio.set_value("Offline Demonstration")
            result.text_area[0].set_value(
                "Please share your OTP to claim the prize."
            )
            result.button[0].click()
            result.run()

        self.assertEqual(len(result.exception), 0)
        self.assertTrue(
            any(
                "OFFLINE DEMONSTRATION - RULE-BASED ANALYSIS"
                in warning.value
                for warning in result.warning
            )
        )
        self.assertTrue(any(metric.label == "Severity" for metric in result.metric))
        self.assertTrue(
            any(
                "Matched rules and score contributions" in item.value
                for item in result.subheader
            )
        )
        self.assertTrue(
            any(
                "Transport-security warnings" in item.value
                for item in result.subheader
            )
        )
        request.assert_called_once_with("Please share your OTP to claim the prize.")

    def test_failed_live_submission_clears_previous_offline_report(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
        with (
            patch(
                "frontend.api_client.ScamShieldAPIClient.health_check",
                return_value={"status": "ok", "service": "mock"},
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.list_history",
                return_value=[],
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.create_offline_investigation",
                return_value=InvestigationReport(
                    investigation_mode="offline_demo",
                    risk_level="Medium",
                    category="lottery_prize",
                    risk_score=50,
                    summary="OFFLINE DEMONSTRATION - RULE-BASED ANALYSIS. Mock report.",
                ).model_dump(mode="json"),
            ),
            patch(
                "frontend.api_client.ScamShieldAPIClient.create_investigation",
                side_effect=APIClientError(
                    "Gemini quota exhausted",
                    status_code=429,
                    error_code="gemini_quota_exhausted",
                ),
            ),
        ):
            result = AppTest.from_file(str(dashboard_path)).run()
            next(
                widget for widget in result.radio
                if widget.label == "Investigation mode"
            ).set_value("Offline Demonstration")
            result.text_area[0].set_value("A prize message")
            result.button[0].click()
            result.run()
            next(
                widget for widget in result.radio
                if widget.label == "Investigation mode"
            ).set_value("Live AI")
            result.button[0].click()
            result.run()

        self.assertEqual(len(result.exception), 0)
        self.assertTrue(
            any("Gemini quota is exhausted" in item.value for item in result.warning)
        )
        self.assertEqual(result.session_state["latest_reports_by_mode"], {})
        self.assertTrue(result.session_state["investigation_history"])
        self.assertFalse(
            any(
                "Offline investigation completed successfully."
                in item.value
                for item in result.success
            )
        )


if __name__ == "__main__":
    unittest.main()

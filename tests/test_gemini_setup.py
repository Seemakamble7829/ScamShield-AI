import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from google.genai.errors import ClientError

from app import config
from app.gemini_service import (
    _normalize_generated_prose,
    analyze_message,
)
from app.schemas import KnowledgeCitation, ScamAnalysis


class GeminiSetupTests(unittest.TestCase):
    def test_missing_api_key_raises_clear_error(self):
        with patch.object(config, "GEMINI_API_KEY", None):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                config.get_gemini_client()

    def test_default_model_is_configured(self):
        self.assertTrue(config.GEMINI_MODEL)
        self.assertIn("gemini", config.GEMINI_MODEL.lower())

    def test_client_uses_configured_timeout_without_sdk_retries(self):
        client = Mock()
        with (
            patch.object(config, "GEMINI_API_KEY", "test-key"),
            patch.object(config, "GEMINI_REQUEST_TIMEOUT_MS", 1234),
            patch("app.config.genai.Client", return_value=client) as create_client,
        ):
            result = config.get_gemini_client()

        self.assertIs(result, client)
        options = create_client.call_args.kwargs["http_options"]
        self.assertEqual(options.timeout, 1234)
        self.assertEqual(options.retry_options.attempts, 1)


class ScamAnalysisTests(unittest.TestCase):
    def test_normalizes_punctuation_spacing_but_preserves_evidence_quotes(self):
        analysis = ScamAnalysis(
            risk_level="High",
            category="phishing",
            suspicious_indicators=[
                {
                    "indicator": "Urgency,or pressure",
                    "evidence_quote": "Pay now,or lose access",
                    "explanation": "A demand,or threat.",
                    "basis": "observed",
                }
            ],
            observed_facts=[],
            assessment="A demand,or suspicious links.",
            recommendations=["Do not click,or reply."],
        )

        result = _normalize_generated_prose(analysis)

        self.assertEqual(result.assessment, "A demand, or suspicious links.")
        self.assertEqual(result.recommendations, ["Do not click, or reply."])
        self.assertEqual(
            result.suspicious_indicators[0].explanation,
            "A demand, or threat.",
        )
        self.assertEqual(
            result.suspicious_indicators[0].evidence_quote,
            "Pay now,or lose access",
        )

    def test_empty_message_is_rejected_without_api_call(self):
        with patch("app.gemini_service.get_gemini_client") as get_client:
            with self.assertRaisesRegex(ValueError, "cannot be empty"):
                analyze_message("  ")
        get_client.assert_not_called()

    def test_gemini_timeout_is_explicit_and_does_not_log_message(self):
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=unittest.mock.Mock(
                    side_effect=httpx.ReadTimeout("upstream timeout")
                )
            )
        )
        private_message = "private-user-message-do-not-log"
        with (
            patch("app.gemini_service.get_gemini_client", return_value=client),
            self.assertLogs("app.gemini_service", level="INFO") as logs,
        ):
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                analyze_message(private_message, request_id="test-request")

        self.assertNotIn(private_message, "\n".join(logs.output))

    def test_api_error_preserves_safe_provider_reason_and_redacts_api_key(self):
        secret_like_key = "AIza" + "A" * 35
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=unittest.mock.Mock(
                    side_effect=ClientError(
                        400,
                        {
                            "error": {
                                "code": 400,
                                "status": "INVALID_ARGUMENT",
                                "message": f"Unknown model; key={secret_like_key}",
                            }
                        },
                    )
                )
            )
        )

        with patch("app.gemini_service.get_gemini_client", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "Unknown model") as raised:
                analyze_message("Suspicious content", request_id="trace-test")

        self.assertNotIn(secret_like_key, str(raised.exception))
        self.assertIn("INVALID_ARGUMENT", str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, ClientError)

    def test_parsed_response_is_validated_and_returned(self):
        expected = ScamAnalysis(
            risk_level="High",
            category="phishing",
            suspicious_indicators=[
                {
                    "indicator": "Urgent payment request",
                    "evidence_quote": "Pay now",
                    "explanation": "It pressures the recipient to act quickly.",
                    "basis": "observed",
                }
            ],
            observed_facts=["The text requests payment."],
            assessment="The message has warning signs,or indicators but is not confirmed fraud.",
            recommendations=["Verify requests,or notices independently."],
            knowledge_sources=[],
        )
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=unittest.mock.Mock(
                    return_value=SimpleNamespace(parsed=expected)
                )
            )
        )

        with patch("app.gemini_service.get_gemini_client", return_value=client):
            result = analyze_message("Pay now")

        self.assertEqual(
            result.assessment,
            "The message has warning signs, or indicators but is not confirmed fraud.",
        )
        self.assertEqual(
            result.recommendations,
            ["Verify requests, or notices independently."],
        )
        self.assertEqual(
            result.suspicious_indicators[0].evidence_quote,
            "Pay now",
        )
        client.models.generate_content.assert_called_once()

    def test_invalid_structured_response_is_rejected(self):
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=unittest.mock.Mock(
                    return_value=SimpleNamespace(text='{"risk_level":"certain"}')
                )
            )
        )
        with patch("app.gemini_service.get_gemini_client", return_value=client):
            with self.assertRaises(ValueError):
                analyze_message("Suspicious content")

    def test_unavailable_citation_is_rejected(self):
        response = ScamAnalysis(
            risk_level="Low",
            category="unclear",
            suspicious_indicators=[],
            observed_facts=[],
            assessment="No clear signal.",
            recommendations=[],
            knowledge_sources=["[9]"],
        )
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=unittest.mock.Mock(
                    return_value=SimpleNamespace(parsed=response)
                )
            )
        )
        with patch("app.gemini_service.get_gemini_client", return_value=client):
            with self.assertRaisesRegex(ValueError, "citation"):
                analyze_message(
                    "Ordinary message",
                    knowledge_context="[1] Source: advice.txt\nGeneral advice",
                    allowed_source_refs=["[1]"],
                )

    def test_cited_source_is_returned_as_verified_citation_metadata(self):
        response = ScamAnalysis(
            risk_level="Low",
            category="unclear",
            suspicious_indicators=[],
            observed_facts=[],
            assessment="No clear signal.",
            recommendations=[],
            knowledge_sources=["[1]"],
        )
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=unittest.mock.Mock(
                    return_value=SimpleNamespace(parsed=response)
                )
            )
        )
        source = KnowledgeCitation(
            reference_id="[1]",
            source="guide.txt",
            chunk_index=3,
            distance=0.25,
        )
        with patch("app.gemini_service.get_gemini_client", return_value=client):
            result = analyze_message(
                "Ordinary message",
                knowledge_context="[1] Source: guide.txt\nGeneral advice",
                citation_metadata={"[1]": source},
            )

        self.assertEqual(result.knowledge_citations, [source])


if __name__ == "__main__":
    unittest.main()

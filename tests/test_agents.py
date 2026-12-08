import unittest
from unittest.mock import Mock, patch

from app.agents import (
    MessageAnalysisAgent,
    RAGKnowledgeAgent,
    ReportGenerationAgent,
    RiskAssessmentAgent,
    URLInvestigationAgent,
)
from app.knowledge_base import RetrievedChunk
from app.schemas import (
    KnowledgeCitation,
    RAGKnowledgeResult,
    RiskAssessment,
    ScamAnalysis,
    URLInvestigation,
)


def build_analysis(risk_level="Low", citations=None):
    return ScamAnalysis(
        risk_level=risk_level,
        category="phishing" if risk_level != "Low" else "unclear",
        suspicious_indicators=[],
        observed_facts=[],
        assessment="No confirmed fraud.",
        recommendations=["Verify unexpected requests independently."],
        knowledge_sources=[],
        knowledge_citations=citations or [],
    )


class MessageAnalysisAgentTests(unittest.TestCase):
    def test_passes_retrieved_context_and_citations_to_message_service(self):
        knowledge = RAGKnowledgeResult(
            query="password",
            context="[1] Source: guide.txt\nNever share passwords.",
            references=[
                {
                    "reference_id": "[1]",
                    "source": "guide.txt",
                    "chunk_index": 0,
                    "distance": 0.1,
                    "text": "Never share passwords.",
                }
            ],
        )
        with patch("app.agents.analyze_message", return_value=build_analysis()) as call:
            result = MessageAnalysisAgent().run("Suspicious text", knowledge)

        self.assertEqual(result.risk_level, "Low")
        self.assertEqual(call.call_args.kwargs["knowledge_context"], knowledge.context)
        self.assertEqual(
            call.call_args.kwargs["citation_metadata"]["[1]"].source,
            "guide.txt",
        )
        self.assertEqual(
            call.call_args.kwargs["citation_metadata"]["[1]"].excerpt,
            "Never share passwords.",
        )


class URLInvestigationAgentTests(unittest.TestCase):
    def test_http_is_a_separate_transport_warning_not_a_suspicious_signal(self):
        result = URLInvestigationAgent().run("Visit http://example.invalid")

        self.assertEqual(result.findings, [])
        self.assertEqual(result.risk_level, "Low")
        self.assertEqual(len(result.transport_warnings), 1)
        self.assertIn(
            "not proof of a scam",
            result.transport_warnings[0].explanation,
        )

    def test_detects_static_url_signals_without_network_access(self):
        agent = URLInvestigationAgent()
        with patch("socket.getaddrinfo", side_effect=AssertionError("network lookup")):
            result = agent.run(
                "Verify at http://192.0.2.1/login and "
                "https://trusted.example@evil.example/path"
            )

        self.assertEqual(len(result.analyzed_urls), 2)
        self.assertEqual(result.risk_level, "High")
        self.assertIn(
            "URL contains user information",
            [finding.indicator for finding in result.findings],
        )
        self.assertIn(
            "URL uses a literal IP address",
            [finding.indicator for finding in result.findings],
        )
        self.assertIn("or opened", result.limitations[0])

    def test_reports_punycode_and_deduplicates_links(self):
        result = URLInvestigationAgent().run(
            "Visit https://xn--e1afmkfd.example/path. "
            "Again https://xn--e1afmkfd.example/path."
        )
        self.assertEqual(len(result.analyzed_urls), 1)
        self.assertEqual(result.risk_level, "Medium")
        self.assertIn("punycode", result.findings[0].indicator.lower())

    def test_extracts_bare_domains_and_html_encoded_urls(self):
        result = URLInvestigationAgent().run(
            "Visit support.example.invalid/help and "
            "&lt;https://secure.example.invalid/account&gt;"
        )
        self.assertEqual(
            result.analyzed_urls,
            [
                "support.example.invalid/help",
                "https://secure.example.invalid/account",
            ],
        )
        self.assertEqual(result.findings, [])

    def test_inspects_redirect_parameter_without_following_it(self):
        result = URLInvestigationAgent().run(
            "https://short.example.invalid/continue?next="
            "https%3A%2F%2Flogin.example.invalid%2Fverify"
        )
        self.assertEqual(len(result.analyzed_urls), 2)
        self.assertTrue(
            any(
                finding.indicator
                == "Redirect parameter contains a different destination host"
                for finding in result.findings
            )
        )
        self.assertIn("login.example.invalid", result.analyzed_urls[1])

    def test_extracts_bare_redirect_target_and_flags_deep_host(self):
        result = URLInvestigationAgent().run(
            "https://service.example.invalid/continue?next="
            "accounts.login.verify.example.invalid"
        )
        self.assertIn("accounts.login.verify.example.invalid", result.analyzed_urls)
        self.assertTrue(
            any(
                finding.indicator
                == "Hostname has unusually many subdomain levels"
                for finding in result.findings
            )
        )

    def test_flags_shortened_links_without_expanding_them(self):
        result = URLInvestigationAgent().run("Check https://bit.ly/abc123")
        self.assertIn(
            "URL uses a link-shortening service",
            [finding.indicator for finding in result.findings],
        )
        self.assertEqual(result.analyzed_urls, ["https://bit.ly/abc123"])

    def test_rejects_oversized_input(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            URLInvestigationAgent().run("x" * 50_001)

    def test_no_url_is_reported_as_low_without_invented_findings(self):
        result = URLInvestigationAgent().run("Your receipt is ready.")
        self.assertEqual(result.analyzed_urls, [])
        self.assertEqual(result.findings, [])
        self.assertEqual(result.risk_level, "Low")

    def test_empty_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            URLInvestigationAgent().run(" ")


class RAGKnowledgeAgentTests(unittest.TestCase):
    def test_returns_retrieved_text_and_reference_metadata(self):
        knowledge_base = Mock()
        knowledge_base.search.return_value = [
            RetrievedChunk(
                "Never share a password.",
                "guide.txt",
                2,
                0.12,
                "[1]",
            )
        ]
        result = RAGKnowledgeAgent(knowledge_base).run("password", top_k=2)

        self.assertEqual(result.references[0].reference_id, "[1]")
        self.assertEqual(result.references[0].source, "guide.txt")
        self.assertIn("Never share a password.", result.context)
        knowledge_base.search.assert_called_once_with(
            "password",
            top_k=2,
            metadata_filter=None,
            request_id="untracked",
        )

    def test_closes_knowledge_base_created_by_agent(self):
        knowledge_base = Mock()
        knowledge_base.search.return_value = []
        with patch("app.agents.KnowledgeBase", return_value=knowledge_base):
            RAGKnowledgeAgent().run("password")
        knowledge_base.close.assert_called_once()


class RiskAssessmentAgentTests(unittest.TestCase):
    def test_uses_highest_risk_from_message_and_static_url_results(self):
        url_result = URLInvestigation(
            analyzed_urls=["http://192.0.2.1"],
            findings=[
                {
                    "indicator": "URL uses a literal IP address",
                    "evidence_quote": "http://192.0.2.1",
                    "explanation": "Verify this destination independently.",
                    "severity": "Medium",
                }
            ],
            transport_warnings=[
                {
                    "indicator": "URL does not use HTTPS",
                    "evidence_quote": "http://192.0.2.1",
                    "explanation": "HTTP is not proof of a scam.",
                    "severity": "Medium",
                }
            ],
            risk_level="Medium",
        )
        result = RiskAssessmentAgent().run(
            build_analysis("Low"),
            url_result,
        )
        self.assertEqual(result.risk_level, "Medium")
        self.assertIn("trusted channel", result.recommendations[-1])

    def test_preserves_message_high_risk(self):
        result = RiskAssessmentAgent().run(
            build_analysis("High"),
            URLInvestigation(risk_level="Low"),
        )
        self.assertEqual(result.risk_level, "High")


class ReportGenerationAgentTests(unittest.TestCase):
    def test_aggregates_agent_outputs_and_citations(self):
        citation = KnowledgeCitation(
            reference_id="[1]",
            source="guide.txt",
            chunk_index=0,
            distance=0.15,
        )
        analysis = build_analysis("High", citations=[citation])
        assessment = RiskAssessment(
            risk_level="High",
            category="phishing",
            rationale=["Message presents a high risk."],
            recommendations=["Do not click the link."],
        )
        urls = URLInvestigation(
            analyzed_urls=["http://192.0.2.1"],
            findings=[
                {
                    "indicator": "URL uses a literal IP address",
                    "evidence_quote": "http://192.0.2.1",
                    "explanation": "Verify this destination independently.",
                    "severity": "Medium",
                }
            ],
            transport_warnings=[
                {
                    "indicator": "URL does not use HTTPS",
                    "evidence_quote": "http://192.0.2.1",
                    "explanation": "HTTP is not proof of a scam.",
                    "severity": "Medium",
                }
            ],
            risk_level="Medium",
        )

        report = ReportGenerationAgent().run(
            analysis,
            assessment,
            urls,
            executed_agents=["message_analysis", "url_investigation"],
        )

        self.assertEqual(report.risk_level, "High")
        self.assertEqual(report.knowledge_citations, [citation])
        self.assertEqual(len(report.url_indicators), 1)
        self.assertEqual(len(report.url_transport_warnings), 1)
        self.assertEqual(
            [execution.agent_name for execution in report.executed_agents],
            ["message_analysis", "url_investigation", "report_generation"],
        )


if __name__ == "__main__":
    unittest.main()

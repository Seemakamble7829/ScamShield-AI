import unittest
from unittest.mock import Mock, patch

from app.schemas import (
    RAGKnowledgeResult,
    RiskAssessment,
    ScamAnalysis,
    URLInvestigation,
)
from app.gemini_errors import GeminiAPIError
from app.workflow import (
    _is_retryable_gemini_error,
    build_investigation_graph,
    run_investigation,
)


def build_analysis(risk_level="Low"):
    return ScamAnalysis(
        risk_level=risk_level,
        category="phishing" if risk_level != "Low" else "unclear",
        suspicious_indicators=[],
        observed_facts=[],
        assessment="No confirmed fraud.",
        recommendations=["Verify unexpected requests independently."],
    )


class FakeMessageAgent:
    name = "message_analysis"

    def __init__(self, result=None, failure=None):
        self.result = result or build_analysis()
        self.failure = failure
        self.calls = 0

    def run(self, _message, knowledge=None, request_id="untracked"):
        self.calls += 1
        if self.failure is not None:
            error = self.failure
            self.failure = None
            raise error
        return self.result


class FakeURLAgent:
    name = "url_investigation"

    def __init__(self, has_urls=False):
        self.has_urls = has_urls
        self.calls = 0

    def run(self, _message):
        self.calls += 1
        return URLInvestigation(
            analyzed_urls=["https://example.invalid"] if self.has_urls else [],
            risk_level="Low",
        )


class FakeKnowledgeAgent:
    name = "rag_knowledge"

    def __init__(self):
        self.calls = 0

    def run(self, query, **_kwargs):
        self.calls += 1
        return RAGKnowledgeResult(query=query)


class FakeRiskAgent:
    name = "risk_assessment"

    def run(self, message_analysis, url_investigation=None):
        return RiskAssessment(
            risk_level=message_analysis.risk_level,
            category=message_analysis.category,
            rationale=["Risk derived from tested agent results."],
            recommendations=message_analysis.recommendations,
        )


class InvestigationWorkflowTests(unittest.TestCase):
    def build_graph(self, **overrides):
        dependencies = {
            "message_agent": FakeMessageAgent(),
            "url_agent": FakeURLAgent(),
            "knowledge_agent": FakeKnowledgeAgent(),
            "risk_agent": FakeRiskAgent(),
        }
        dependencies.update(overrides)
        return build_investigation_graph(**dependencies), dependencies

    def test_routes_without_rag_when_knowledge_is_disabled(self):
        graph, agents = self.build_graph()
        result = graph.invoke(
            {
                "message": "A routine message",
                "knowledge_enabled": False,
                "agent_executions": [],
            }
        )

        self.assertEqual(agents["knowledge_agent"].calls, 0)
        self.assertEqual(result["report"].risk_level, "Low")
        self.assertIn(
            ("rag_knowledge", "skipped"),
            [
                (record.agent_name, record.status)
                for record in result["report"].executed_agents
            ],
        )
        self.assertIn(
            ("url_investigation", "skipped"),
            [
                (record.agent_name, record.status)
                for record in result["report"].executed_agents
            ],
        )

    def test_routes_through_rag_when_enabled(self):
        graph, agents = self.build_graph(url_agent=FakeURLAgent(has_urls=True))
        result = graph.invoke(
            {
                "message": "Review https://example.invalid",
                "knowledge_enabled": True,
                "top_k": 2,
                "max_distance": 0.5,
                "source_filter": {"source": "guide.txt"},
                "agent_executions": [],
            }
        )

        self.assertEqual(agents["knowledge_agent"].calls, 1)
        self.assertTrue(result["report"].analyzed_urls)
        self.assertIn(
            ("rag_knowledge", "completed"),
            [
                (record.agent_name, record.status)
                for record in result["report"].executed_agents
            ],
        )
        self.assertIn(
            ("url_investigation", "completed"),
            [
                (record.agent_name, record.status)
                for record in result["report"].executed_agents
            ],
        )

    def test_retries_temporary_message_api_error_and_succeeds(self):
        message_agent = FakeMessageAgent(failure=RuntimeError("503 UNAVAILABLE"))
        graph, agents = self.build_graph(message_agent=message_agent)

        with patch("app.workflow.time.sleep") as sleep:
            result = graph.invoke(
                {
                    "message": "Test message",
                    "knowledge_enabled": False,
                    "agent_executions": [],
                }
            )

        self.assertEqual(agents["message_agent"].calls, 2)
        sleep.assert_called_once_with(0.2)
        self.assertEqual(result["report"].risk_level, "Low")

    def test_respects_bounded_provider_retry_delay(self):
        from google.genai.errors import ServerError

        provider_error = GeminiAPIError(
            ServerError(
                503,
                {
                    "error": {
                        "code": 503,
                        "status": "UNAVAILABLE",
                        "message": "Try again later.",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                "retryDelay": "2s",
                            }
                        ],
                    }
                },
            )
        )
        message_agent = FakeMessageAgent(failure=provider_error)
        graph, agents = self.build_graph(message_agent=message_agent)
        with patch("app.workflow.time.sleep") as sleep:
            result = graph.invoke(
                {
                    "message": "Test message",
                    "knowledge_enabled": False,
                    "agent_executions": [],
                }
            )
        self.assertEqual(agents["message_agent"].calls, 2)
        sleep.assert_called_once_with(2.0)
        self.assertEqual(result["report"].risk_level, "Low")

    def test_does_not_retry_non_transient_errors(self):
        message_agent = FakeMessageAgent(failure=RuntimeError("400 INVALID_ARGUMENT"))
        graph, agents = self.build_graph(message_agent=message_agent)
        with self.assertRaisesRegex(RuntimeError, "400 INVALID_ARGUMENT"):
            graph.invoke(
                {
                    "message": "Test message",
                    "knowledge_enabled": False,
                    "agent_executions": [],
                }
            )
        self.assertEqual(agents["message_agent"].calls, 1)

    def test_retry_classifier_only_accepts_temporary_api_conditions(self):
        self.assertTrue(_is_retryable_gemini_error(RuntimeError("503 UNAVAILABLE")))
        self.assertFalse(_is_retryable_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED")))
        self.assertFalse(_is_retryable_gemini_error(RuntimeError("400 INVALID_ARGUMENT")))

    def test_quota_error_is_not_retried(self):
        from google.genai.errors import ClientError

        error = GeminiAPIError(
            ClientError(
                429,
                {
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Daily free-tier quota exceeded.",
                    }
                },
            )
        )
        message_agent = FakeMessageAgent(failure=error)
        graph, agents = self.build_graph(message_agent=message_agent)

        with self.assertRaisesRegex(GeminiAPIError, "Daily free-tier quota exceeded"):
            graph.invoke(
                {
                    "message": "Test message",
                    "knowledge_enabled": False,
                    "agent_executions": [],
                }
            )

        self.assertEqual(agents["message_agent"].calls, 1)

    def test_run_investigation_validates_input_before_graph(self):
        graph = Mock()
        with self.assertRaisesRegex(ValueError, "Message cannot be empty"):
            run_investigation(" ", graph=graph)
        with self.assertRaisesRegex(ValueError, "top_k"):
            run_investigation("message", top_k=0, graph=graph)
        graph.invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()

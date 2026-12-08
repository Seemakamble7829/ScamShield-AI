import logging
import time
import uuid
from contextlib import contextmanager
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents import (
    MessageAnalysisAgent,
    RAGKnowledgeAgent,
    ReportGenerationAgent,
    RiskAssessmentAgent,
    URLInvestigationAgent,
)
from app.config import GEMINI_RETRY_MAX_WAIT_SECONDS, RETRIEVAL_MAX_DISTANCE
from app.gemini_errors import GeminiAPIError
from app.schemas import (
    AgentExecution,
    InvestigationReport,
    RAGKnowledgeResult,
    RiskAssessment,
    ScamAnalysis,
    URLInvestigation,
)

logger = logging.getLogger(__name__)


@contextmanager
def _agent_trace(request_id: str, agent_name: str):
    started = time.monotonic()
    logger.info("request_id=%s agent=%s event=started", request_id, agent_name)
    try:
        yield
    except Exception as exc:
        logger.error(
            "request_id=%s agent=%s event=failed error_type=%s",
            request_id,
            agent_name,
            type(exc).__name__,
        )
        raise
    else:
        logger.info(
            "request_id=%s agent=%s event=completed elapsed_ms=%d",
            request_id,
            agent_name,
            int((time.monotonic() - started) * 1000),
        )


class InvestigationState(TypedDict, total=False):
    request_id: str
    message: str
    knowledge_enabled: bool
    top_k: int
    max_distance: float
    source_filter: dict[str, Any] | None
    url_investigation: URLInvestigation
    knowledge_result: RAGKnowledgeResult
    message_analysis: ScamAnalysis
    risk_assessment: RiskAssessment
    agent_executions: list[AgentExecution]
    report: InvestigationReport


def _is_retryable_gemini_error(error: Exception) -> bool:
    """Retry transient server failures, not quota/rate-limit client errors."""
    if isinstance(error, GeminiAPIError):
        return error.retryable

    message = str(error).upper()
    retryable_signals = (
        "500",
        "502",
        "503",
        "504",
        "UNAVAILABLE",
        "INTERNAL",
        "DEADLINE_EXCEEDED",
    )
    return any(signal in message for signal in retryable_signals)


def _run_provider_step(action, request_id: str, agent_name: str):
    """Retry one transient provider failure, honoring bounded provider delay data."""
    try:
        return action()
    except Exception as error:
        if not _is_retryable_gemini_error(error):
            raise
        provider_delay = getattr(error, "retry_after_seconds", None)
        if provider_delay is not None:
            if provider_delay > GEMINI_RETRY_MAX_WAIT_SECONDS:
                raise
            delay = provider_delay
        else:
            delay = 0.2
        logger.warning(
            "request_id=%s agent=%s event=retry delay_seconds=%.3f",
            request_id,
            agent_name,
            delay,
        )
        if delay:
            time.sleep(delay)
        return action()


def _execution(
    agent_name: str,
    summary: str,
    findings: list[str] | None = None,
    status: str = "completed",
) -> AgentExecution:
    return AgentExecution(
        agent_name=agent_name,
        status=status,
        summary=summary,
        findings=findings or [],
    )


def build_investigation_graph(
    message_agent: MessageAnalysisAgent | None = None,
    url_agent: URLInvestigationAgent | None = None,
    knowledge_agent: RAGKnowledgeAgent | None = None,
    risk_agent: RiskAssessmentAgent | None = None,
    report_agent: ReportGenerationAgent | None = None,
):
    """Compile the conditional multi-agent investigation workflow."""
    message_agent = message_agent or MessageAnalysisAgent()
    url_agent = url_agent or URLInvestigationAgent()
    knowledge_agent = knowledge_agent or RAGKnowledgeAgent()
    risk_agent = risk_agent or RiskAssessmentAgent()
    report_agent = report_agent or ReportGenerationAgent()

    def inspect_url(state: InvestigationState) -> dict[str, Any]:
        with _agent_trace(state.get("request_id", "untracked"), url_agent.name):
            investigation = url_agent.run(state["message"])
        if investigation.analyzed_urls:
            findings = [
                f"{item.indicator}: {item.evidence_quote}"
                for item in investigation.findings
            ]
            record = _execution(
                url_agent.name,
                f"Statically inspected {len(investigation.analyzed_urls)} URL(s); "
                "no links were opened.",
                findings,
            )
        else:
            record = _execution(
                url_agent.name,
                "No URLs were found; URL checks were skipped.",
                status="skipped",
            )
        return {
            "url_investigation": investigation,
            "agent_executions": [record],
        }

    def route_after_url(state: InvestigationState) -> str:
        return "knowledge" if state.get("knowledge_enabled", False) else "message"

    def retrieve_knowledge(state: InvestigationState) -> dict[str, Any]:
        request_id = state.get("request_id", "untracked")
        with _agent_trace(request_id, knowledge_agent.name):
            result = _run_provider_step(
                lambda: knowledge_agent.run(
                    state["message"],
                    top_k=state.get("top_k", 5),
                    metadata_filter=state.get("source_filter"),
                    max_distance=state.get("max_distance", RETRIEVAL_MAX_DISTANCE),
                    request_id=request_id,
                ),
                request_id,
                knowledge_agent.name,
            )
        record = _execution(
            knowledge_agent.name,
            f"Retrieved {len(result.references)} relevant reference chunk(s).",
            [reference.source for reference in result.references],
        )
        return {
            "knowledge_result": result,
            "agent_executions": state.get("agent_executions", []) + [record],
        }

    def analyze_message_node(state: InvestigationState) -> dict[str, Any]:
        knowledge = state.get("knowledge_result")
        request_id = state.get("request_id", "untracked")
        with _agent_trace(request_id, message_agent.name):
            analysis = _run_provider_step(
                lambda: message_agent.run(
                    state["message"],
                    knowledge=knowledge,
                    request_id=request_id,
                ),
                request_id,
                message_agent.name,
            )
        findings = [
            f"{item.indicator} ({item.basis})"
            for item in analysis.suspicious_indicators
        ]
        record = _execution(
            message_agent.name,
            f"Classified message as {analysis.risk_level} risk / {analysis.category}.",
            findings,
        )
        return {
            "message_analysis": analysis,
            "agent_executions": state.get("agent_executions", []) + [record],
        }

    def assess_risk(state: InvestigationState) -> dict[str, Any]:
        with _agent_trace(
            state.get("request_id", "untracked"),
            risk_agent.name,
        ):
            assessment = risk_agent.run(
                state["message_analysis"],
                state["url_investigation"],
            )
        record = _execution(
            risk_agent.name,
            f"Combined findings into a {assessment.risk_level}-risk assessment.",
            assessment.rationale,
        )
        return {
            "risk_assessment": assessment,
            "agent_executions": state.get("agent_executions", []) + [record],
        }

    def generate_report(state: InvestigationState) -> dict[str, Any]:
        request_id = state.get("request_id", "untracked")
        executions = list(state.get("agent_executions", []))
        if not state.get("knowledge_enabled", False):
            executions.append(
                _execution(
                    knowledge_agent.name,
                    "Knowledge retrieval was disabled for this investigation.",
                    status="skipped",
                )
            )
        executed = [
            item.agent_name
            for item in executions
            if item.status == "completed"
        ]
        with _agent_trace(request_id, report_agent.name):
            report = report_agent.run(
                state["message_analysis"],
                state["risk_assessment"],
                state["url_investigation"],
                executed_agents=executed,
            )
        report_record = _execution(
            report_agent.name,
            "Aggregated agent evidence, recommendations, and citations.",
        )
        return {
            "report": report.model_copy(
                update={
                    "analyzed_urls": state["url_investigation"].analyzed_urls,
                    "url_limitations": state["url_investigation"].limitations,
                    "url_transport_warnings": (
                        state["url_investigation"].transport_warnings
                    ),
                    "executed_agents": executions + [report_record],
                }
            )
        }

    graph = StateGraph(InvestigationState)
    graph.add_node("url_investigation", inspect_url)
    graph.add_node("knowledge_retrieval", retrieve_knowledge)
    graph.add_node("message_analysis", analyze_message_node)
    graph.add_node("risk_assessment", assess_risk)
    graph.add_node("report_generation", generate_report)

    graph.add_edge(START, "url_investigation")
    graph.add_conditional_edges(
        "url_investigation",
        route_after_url,
        {"knowledge": "knowledge_retrieval", "message": "message_analysis"},
    )
    graph.add_edge("knowledge_retrieval", "message_analysis")
    graph.add_edge("message_analysis", "risk_assessment")
    graph.add_edge("risk_assessment", "report_generation")
    graph.add_edge("report_generation", END)
    return graph.compile()


def run_investigation(
    message: str,
    knowledge_enabled: bool = False,
    top_k: int = 5,
    max_distance: float = RETRIEVAL_MAX_DISTANCE,
    source_filter: dict[str, Any] | None = None,
    graph: Any | None = None,
    request_id: str | None = None,
) -> InvestigationReport:
    """Run the graph and return its validated investigation report."""
    if not message or not message.strip():
        raise ValueError("Message cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not 0 <= max_distance <= 2:
        raise ValueError("Cosine max_distance must be between 0 and 2.")

    request_id = request_id or str(uuid.uuid4())
    compiled_graph = graph or build_investigation_graph()
    started = time.monotonic()
    logger.info("request_id=%s workflow=investigation event=started", request_id)
    try:
        result = compiled_graph.invoke(
            {
                "request_id": request_id,
                "message": message,
                "knowledge_enabled": knowledge_enabled,
                "top_k": top_k,
                "max_distance": max_distance,
                "source_filter": source_filter,
                "agent_executions": [],
            }
        )
        report = InvestigationReport.model_validate(result["report"])
    except Exception as exc:
        logger.error(
            "request_id=%s workflow=investigation event=failed error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise
    logger.info(
        "request_id=%s workflow=investigation event=completed elapsed_ms=%d",
        request_id,
        int((time.monotonic() - started) * 1000),
    )
    return report

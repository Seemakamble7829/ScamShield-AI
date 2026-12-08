from typing import Any, Literal

from pydantic import BaseModel, Field


RiskLevel = Literal["Low", "Medium", "High"]
AgentStatus = Literal["completed", "skipped", "failed"]
ScamCategory = Literal[
    "phishing",
    "job_offer",
    "investment",
    "lottery_prize",
    "impersonation",
    "romance",
    "shopping",
    "technical_support",
    "other",
    "unclear",
]


class ScamIndicator(BaseModel):
    indicator: str = Field(description="The potentially suspicious signal.")
    evidence_quote: str = Field(
        description="An exact excerpt from the submitted text, or an empty string if inferred."
    )
    explanation: str = Field(description="Why this signal may be relevant.")
    basis: Literal["observed", "inferred"] = Field(
        description="Observed means supported by a quoted excerpt; inferred means it is a possibility."
    )


class KnowledgeCitation(BaseModel):
    reference_id: str
    source: str
    chunk_index: int = Field(ge=0)
    distance: float = Field(ge=0)
    excerpt: str = ""


class ScamAnalysis(BaseModel):
    risk_level: RiskLevel
    category: ScamCategory
    suspicious_indicators: list[ScamIndicator]
    observed_facts: list[str] = Field(
        description="Relevant details stated in the submitted text, not independently verified facts."
    )
    assessment: str
    recommendations: list[str]
    knowledge_sources: list[str] = Field(
        default_factory=list,
        description="Retrieved reference IDs such as [1], only when provided in the analysis context.",
    )
    knowledge_citations: list[KnowledgeCitation] = Field(default_factory=list)


class AgentExecution(BaseModel):
    agent_name: str
    status: AgentStatus
    summary: str
    findings: list[str] = Field(default_factory=list)


class URLIndicator(BaseModel):
    indicator: str
    evidence_quote: str
    explanation: str
    severity: RiskLevel


class RiskContribution(BaseModel):
    rule: str
    points: int = Field(ge=0)
    evidence_quotes: list[str] = Field(default_factory=list)
    explanation: str


class URLInvestigation(BaseModel):
    analyzed_urls: list[str] = Field(default_factory=list)
    findings: list[URLIndicator] = Field(default_factory=list)
    transport_warnings: list[URLIndicator] = Field(default_factory=list)
    risk_level: RiskLevel = "Low"
    limitations: list[str] = Field(
        default_factory=lambda: [
            "Static URL parsing only; submitted URLs are not sent to reputation services, resolved, or opened."
        ]
    )


class RetrievedKnowledge(BaseModel):
    reference_id: str
    source: str
    chunk_index: int = Field(ge=0)
    distance: float = Field(ge=0)
    text: str


class RAGKnowledgeResult(BaseModel):
    query: str
    references: list[RetrievedKnowledge] = Field(default_factory=list)
    context: str = ""


class RiskAssessment(BaseModel):
    risk_level: RiskLevel
    category: ScamCategory
    rationale: list[str]
    recommendations: list[str]


class InvestigationReport(BaseModel):
    investigation_id: str | None = None
    timestamp: str | None = None
    investigation_type: Literal["message", "url"] = "message"
    investigation_mode: Literal["live_ai", "offline_demo", "static_url"] = "live_ai"
    status: Literal["completed"] = "completed"
    risk_score: float | None = None
    risk_level: RiskLevel
    category: ScamCategory
    summary: str
    assessment: str = ""
    observed_facts: list[str] = Field(default_factory=list)
    risk_factors: list[str] = Field(default_factory=list)
    risk_contributions: list[RiskContribution] = Field(default_factory=list)
    suspicious_indicators: list[ScamIndicator] = Field(default_factory=list)
    url_indicators: list[URLIndicator] = Field(default_factory=list)
    url_transport_warnings: list[URLIndicator] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    analyzed_urls: list[str] = Field(default_factory=list)
    url_limitations: list[str] = Field(default_factory=list)
    knowledge_citations: list[KnowledgeCitation] = Field(default_factory=list)
    executed_agents: list[AgentExecution] = Field(default_factory=list)


class InvestigationHistoryRecord(BaseModel):
    investigation_id: str
    timestamp: str
    investigation_type: Literal["message", "url"]
    investigation_mode: Literal["live_ai", "offline_demo", "static_url"] = "live_ai"
    submitted_content: str | None = None
    risk_category: RiskLevel
    risk_score: float | None = None
    scam_category: ScamCategory | None = None
    status: Literal["completed"]
    report_data: dict[str, Any]


class HistoryDeleteResponse(BaseModel):
    deleted: bool

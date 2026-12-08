import ipaddress
import html
import re
from urllib.parse import parse_qs, urlsplit

from app.gemini_service import analyze_message
from app.knowledge_base import (
    KnowledgeBase,
    prepare_retrieved_context,
)
from app.schemas import (
    AgentExecution,
    InvestigationReport,
    KnowledgeCitation,
    RAGKnowledgeResult,
    RetrievedKnowledge,
    RiskAssessment,
    ScamAnalysis,
    ScamCategory,
    ScamIndicator,
    URLIndicator,
    URLInvestigation,
)

_URL_PATTERN = re.compile(
    r"(?i)\b(?:https?://|www\.)[^\s<>\"']+"
    r"|(?<![@\w])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}"
    r"(?::\d{1,5})?(?:/[^\s<>\"']*)?"
)
_TRAILING_URL_PUNCTUATION = ".,;:!?)]}"
_REDIRECT_PARAMETERS = {
    "continue",
    "dest",
    "destination",
    "next",
    "redirect",
    "redirect_url",
    "return",
    "return_to",
    "returnurl",
    "target",
    "url",
}
_BARE_DOMAIN_PATTERN = re.compile(
    r"(?i)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}"
    r"(?::\d{1,5})?(?:/[^\s<>\"']*)?"
)
_SHORTENER_HOSTS = {
    "bit.ly",
    "cutt.ly",
    "goo.gl",
    "is.gd",
    "ow.ly",
    "t.co",
    "tinyurl.com",
}
_DANGEROUS_DOWNLOAD_SUFFIXES = {".bat", ".cmd", ".exe", ".js", ".msi", ".scr"}
MAX_URL_SCAN_CHARS = 50_000
MAX_URLS_PER_INPUT = 50


def _extract_urls(content: str) -> list[str]:
    decoded_content = html.unescape(content)
    extracted = []
    seen = set()
    for match in _URL_PATTERN.finditer(decoded_content):
        candidate = match.group(0).rstrip(_TRAILING_URL_PUNCTUATION)
        if candidate and candidate not in seen:
            extracted.append(candidate)
            seen.add(candidate)
            if len(extracted) >= MAX_URLS_PER_INPUT:
                break
    return extracted


def _parse_url(url: str):
    normalized_url = url if "://" in url else f"https://{url}"
    parsed = urlsplit(normalized_url)
    hostname = parsed.hostname
    _ = parsed.port
    if not hostname:
        raise ValueError("URL has no hostname.")
    return parsed, hostname.rstrip(".").lower()


class MessageAnalysisAgent:
    """Gemini-powered message classification and suspicious-indicator extraction."""

    name = "message_analysis"

    def run(
        self,
        message: str,
        knowledge: RAGKnowledgeResult | None = None,
        request_id: str = "untracked",
    ) -> ScamAnalysis:
        citation_metadata = {}
        context = ""
        if knowledge is not None:
            context = knowledge.context
            citation_metadata = {
                reference.reference_id: KnowledgeCitation(
                    reference_id=reference.reference_id,
                    source=reference.source,
                    chunk_index=reference.chunk_index,
                    distance=reference.distance,
                    excerpt=reference.text,
                )
                for reference in knowledge.references
            }
        return analyze_message(
            message,
            knowledge_context=context,
            citation_metadata=citation_metadata,
            request_id=request_id,
        )


class URLInvestigationAgent:
    """Inspect URLs locally; do not resolve, open, or send submitted links externally."""

    name = "url_investigation"

    def run(self, content: str) -> URLInvestigation:
        if not content or not content.strip():
            raise ValueError("URL investigation input cannot be empty.")
        if len(content) > MAX_URL_SCAN_CHARS:
            raise ValueError(
                f"URL investigation input exceeds {MAX_URL_SCAN_CHARS} characters."
            )

        extracted = _extract_urls(content)
        indicators: list[URLIndicator] = []
        transport_warnings: list[URLIndicator] = []
        risk_levels = []
        inspected = set()

        def inspect_url(url: str, redirect_source: str | None = None) -> None:
            if url in inspected:
                return
            inspected.add(url)
            try:
                parsed, normalized_host = _parse_url(url)
            except ValueError:
                indicators.append(
                    URLIndicator(
                        indicator="Malformed URL structure",
                        evidence_quote=url,
                        explanation="The URL could not be parsed reliably.",
                        severity="Medium",
                    )
                )
                risk_levels.append("Medium")
                return

            if redirect_source is not None and normalized_host != redirect_source:
                indicators.append(
                    URLIndicator(
                        indicator="Redirect parameter contains a different destination host",
                        evidence_quote=url,
                        explanation="The URL contains a destination parameter pointing to another host. It was parsed locally and not followed; this pattern can be legitimate but makes the final destination less apparent.",
                        severity="Medium",
                    )
                )
                risk_levels.append("Medium")

            if parsed.username is not None or parsed.password is not None:
                indicators.append(
                    URLIndicator(
                        indicator="URL contains user information",
                        evidence_quote=url,
                        explanation="Credentials before the @ symbol can obscure the hostname a person may think they are visiting.",
                        severity="High",
                    )
                )
                risk_levels.append("High")

            try:
                ascii_host = normalized_host.encode("idna").decode("ascii").lower()
            except UnicodeError:
                ascii_host = normalized_host
            if (
                normalized_host.startswith("xn--")
                or ".xn--" in normalized_host
                or ascii_host != normalized_host
            ):
                indicators.append(
                    URLIndicator(
                        indicator="Internationalized hostname uses punycode",
                        evidence_quote=url,
                        explanation="The hostname uses non-ASCII characters or punycode and may be visually confusable; this alone does not establish maliciousness.",
                        severity="Medium",
                    )
                )
                risk_levels.append("Medium")

            if normalized_host.count(".") >= 4:
                indicators.append(
                    URLIndicator(
                        indicator="Hostname has unusually many subdomain levels",
                        evidence_quote=url,
                        explanation="Deeply nested hostnames can make the registered destination harder to recognize. This structural signal is not proof of maliciousness.",
                        severity="Medium",
                    )
                )
                risk_levels.append("Medium")

            try:
                ipaddress.ip_address(normalized_host)
            except ValueError:
                pass
            else:
                indicators.append(
                    URLIndicator(
                        indicator="URL uses a literal IP address",
                        evidence_quote=url,
                        explanation="A direct IP address is less typical for a consumer-facing service and should be independently verified.",
                        severity="Medium",
                    )
                )
                risk_levels.append("Medium")

            if parsed.scheme == "http":
                transport_warnings.append(
                    URLIndicator(
                        indicator="URL does not use HTTPS",
                        evidence_quote=url,
                        explanation="HTTP does not protect the connection in transit; this is a transport warning, not proof of a scam.",
                        severity="Medium",
                    )
                )

            shortener_host = (
                normalized_host[4:]
                if normalized_host.startswith("www.")
                else normalized_host
            )
            if shortener_host in _SHORTENER_HOSTS:
                indicators.append(
                    URLIndicator(
                        indicator="URL uses a link-shortening service",
                        evidence_quote=url,
                        explanation="The final destination is not visible from this shortened link. It was not expanded or opened.",
                        severity="Medium",
                    )
                )
                risk_levels.append("Medium")

            if parsed.path.lower().endswith(tuple(_DANGEROUS_DOWNLOAD_SUFFIXES)):
                indicators.append(
                    URLIndicator(
                        indicator="URL path ends in a potentially executable file type",
                        evidence_quote=url,
                        explanation="The path appears to name a script or executable file. No download was attempted, and the extension alone does not prove maliciousness.",
                        severity="Medium",
                    )
                )
                risk_levels.append("Medium")

            for parameter, values in parse_qs(parsed.query).items():
                if parameter.lower() not in _REDIRECT_PARAMETERS:
                    continue
                for value in values:
                    destination = value.strip().rstrip(_TRAILING_URL_PUNCTUATION)
                    if not destination or destination == url:
                        continue
                    if (
                        "://" not in destination
                        and not re.match(r"(?i)^www\.", destination)
                        and not _BARE_DOMAIN_PATTERN.fullmatch(destination)
                    ):
                        continue
                    if (
                        destination not in extracted
                        and len(extracted) < MAX_URLS_PER_INPUT
                    ):
                        extracted.append(destination)
                    inspect_url(destination, redirect_source=normalized_host)

        for url in extracted:
            inspect_url(url)

        risk_level = (
            "High"
            if "High" in risk_levels
            else "Medium"
            if "Medium" in risk_levels
            else "Low"
        )
        return URLInvestigation(
            analyzed_urls=extracted,
            findings=indicators,
            transport_warnings=transport_warnings,
            risk_level=risk_level,
            limitations=[
                "Static URL parsing only; submitted URLs are not sent to reputation services, resolved, or opened."
            ],
        )


class RAGKnowledgeAgent:
    """Retrieve supporting knowledge chunks and prepare source-aware prompt context."""

    name = "rag_knowledge"

    def __init__(self, knowledge_base: KnowledgeBase | None = None):
        self._knowledge_base = knowledge_base

    def run(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict | None = None,
        max_distance: float | None = None,
        request_id: str = "untracked",
    ) -> RAGKnowledgeResult:
        owns_client = self._knowledge_base is None
        knowledge_base = self._knowledge_base or KnowledgeBase()
        try:
            search_options = {
                "top_k": top_k,
                "metadata_filter": metadata_filter,
            }
            if max_distance is not None:
                search_options["max_distance"] = max_distance
            search_options["request_id"] = request_id
            chunks = knowledge_base.search(query, **search_options)
        finally:
            if owns_client:
                knowledge_base.close()

        context, included_chunks = prepare_retrieved_context(chunks)
        references = [
            RetrievedKnowledge(
                reference_id=chunk.citation_id,
                source=chunk.source,
                chunk_index=chunk.chunk_index,
                distance=chunk.distance,
                text=chunk.text,
            )
            for chunk in included_chunks
        ]
        return RAGKnowledgeResult(query=query, references=references, context=context)


class RiskAssessmentAgent:
    """Combine independent message and static URL results into a cautious risk level."""

    name = "risk_assessment"
    _risk_order = {"Low": 0, "Medium": 1, "High": 2}

    def run(
        self,
        message_analysis: ScamAnalysis,
        url_investigation: URLInvestigation | None = None,
    ) -> RiskAssessment:
        risk_level = message_analysis.risk_level
        rationale = [
            f"Message analysis assessed the risk as {message_analysis.risk_level}."
        ]
        recommendations = list(message_analysis.recommendations)
        if url_investigation is not None:
            rationale.append(
                f"Static URL inspection assessed the risk as {url_investigation.risk_level}."
            )
            if self._risk_order[url_investigation.risk_level] > self._risk_order[risk_level]:
                risk_level = url_investigation.risk_level
            recommendations.extend(
                "Verify the destination through a trusted channel instead of opening the link."
                for _ in url_investigation.findings
            )

        return RiskAssessment(
            risk_level=risk_level,
            category=message_analysis.category,
            rationale=rationale,
            recommendations=list(dict.fromkeys(recommendations)),
        )


class ReportGenerationAgent:
    """Aggregate agent outputs into a concise, citation-aware investigation report."""

    name = "report_generation"

    def run(
        self,
        message_analysis: ScamAnalysis,
        risk_assessment: RiskAssessment,
        url_investigation: URLInvestigation | None = None,
        executed_agents: list[str] | None = None,
    ) -> InvestigationReport:
        citations = {
            citation.reference_id: citation
            for citation in message_analysis.knowledge_citations
        }
        execution_records = [
            AgentExecution(
                agent_name=agent,
                status="completed",
                summary=f"{agent.replace('_', ' ').capitalize()} completed.",
            )
            for agent in executed_agents or []
        ]
        execution_records.append(
            AgentExecution(
                agent_name=self.name,
                status="completed",
                summary="Combined the completed analysis into a final report.",
            )
        )
        summary = (
            f"{risk_assessment.risk_level}-risk {risk_assessment.category} assessment. "
            f"{message_analysis.assessment}"
        )
        return InvestigationReport(
            risk_level=risk_assessment.risk_level,
            category=risk_assessment.category,
            summary=summary,
            assessment=message_analysis.assessment,
            observed_facts=message_analysis.observed_facts,
            risk_factors=risk_assessment.rationale,
            suspicious_indicators=message_analysis.suspicious_indicators,
            url_indicators=(
                url_investigation.findings if url_investigation is not None else []
            ),
            url_transport_warnings=(
                url_investigation.transport_warnings
                if url_investigation is not None
                else []
            ),
            recommendations=risk_assessment.recommendations,
            knowledge_citations=list(citations.values()),
            executed_agents=execution_records,
        )

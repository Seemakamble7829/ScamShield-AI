import re
from collections.abc import Iterable

from app.agents import URLInvestigationAgent
from app.schemas import (
    AgentExecution,
    InvestigationReport,
    RiskContribution,
    ScamCategory,
    ScamIndicator,
)

OFFLINE_MODE_LABEL = "OFFLINE DEMONSTRATION - RULE-BASED ANALYSIS"

_RULES: tuple[tuple[str, str, int, tuple[str, ...]], ...] = (
    (
        "Lottery or prize claim",
        "Unexpected prize claims may be used to solicit fees or personal information.",
        20,
        (
            r"\b(?:you(?:'ve|’ve)?\s+)?(?:won|win|winner)\b.{0,60}\b(?:prize|price\s+pool|lottery|reward|pool|claim)\b(?:\s+\d[\d,]*)?",
            r"\b(?:prize|price\s+pool|lottery|reward|pool)\b.{0,60}\b(?:won|winner|claim)\b",
        ),
    ),
    (
        "Advance payment request",
        "A demand to pay money before receiving a promised benefit is an advance-fee warning sign.",
        30,
        (
            r"\b(?:you\s+)?(?:have\s+to|must|need\s+to)\s+pay\b",
            r"\bpay\s+(?:rs\.?\s*|₹\s*)?\d[\d,]*(?:\.\d{1,2})?\b",
            r"\bpay\b.{0,30}\b(?:fees?|money|payment)\b",
            r"\badvance\s+(?:fee|payment)\b",
        ),
    ),
    (
        "Upfront registration or processing fee",
        "Requests for registration fees before a job or prize is provided are a warning sign.",
        25,
        (
            r"\b(?:registration|processing|application|training)\s+fees?\b",
            r"\bpay\s+(?:an?\s+)?(?:upfront|advance|registration|processing)\s+fee\b",
            r"\badvance payment\b",
        ),
    ),
    (
        "Unrealistic job earnings",
        "Guaranteed or unusually high earnings with little work can indicate a deceptive offer.",
        20,
        (
            r"\bguaranteed\s+(?:income|earnings|salary)\b",
            r"\bearn\s+(?:(?:rs\.?|₹)\s*)?\d[\d,]*(?:\.\d{1,2})?\s*(?:per|a)\s*(?:day|week|month)\b",
            r"\b(?:easy|effortless)\s+money\b",
        ),
    ),
    (
        "Request for an OTP or verification code",
        "One-time passwords and verification codes should not be shared with another person.",
        30,
        (
            r"\b(?:share|send|tell|reply\s+with|provide)\b.{0,40}\b(?:otp|one[- ]time password|verification code)\b",
            r"\b(?:otp|one[- ]time password|verification code)\b.{0,40}\b(?:share|send|tell|reply|provide)\b",
        ),
    ),
    (
        "Request for password or banking credentials",
        "Unsolicited requests for passwords or banking details can enable account theft.",
        30,
        (
            r"\b(?:send|share|provide|verify|confirm|enter)\b.{0,50}\b(?:password|banking credentials|card number|pin)\b",
            r"\b(?:password|banking credentials|card number|pin)\b.{0,50}\b(?:send|share|provide|verify|confirm|enter)\b",
        ),
    ),
)
_URGENCY = re.compile(
    r"\b(?:act now|immediately|urgent|final notice|within \d+ hours?|"
    r"account (?:will be )?suspended|expires today|limited time|limited vacancies)\b",
    re.IGNORECASE,
)


def _find_matches(patterns: Iterable[str], message: str) -> list[str]:
    matches = []
    seen = set()
    for pattern in patterns:
        for match in re.finditer(pattern, message, re.IGNORECASE):
            end = match.end()
            while end < len(message) and message[end] in ".,!?;:":
                end += 1
            quote = message[match.start():end].strip()
            normalized = quote.casefold()
            if normalized not in seen:
                matches.append(quote)
                seen.add(normalized)
    return matches


def _category_for(
    message: str,
    indicator_names: list[str],
) -> ScamCategory:
    lowered = message.casefold()
    if "Unrealistic job earnings" in indicator_names or "Upfront registration or processing fee" in indicator_names:
        if any(word in lowered for word in ("job", "work", "salary", "employment", "hiring")):
            return "job_offer"
    if "Lottery or prize claim" in indicator_names:
        return "lottery_prize"
    if "Request for password or banking credentials" in indicator_names:
        return "phishing"
    if any(word in lowered for word in ("investment", "crypto", "trading", "returns")):
        return "investment"
    if "Request for an OTP or verification code" in indicator_names:
        return "phishing"
    return "unclear" if not indicator_names else "other"


def analyze_offline(message: str) -> InvestigationReport:
    """Create a deterministic rule-based demonstration report without network calls."""
    if not message or not message.strip():
        raise ValueError("Message cannot be empty.")
    if len(message) > 50_000:
        raise ValueError("Message cannot exceed 50000 characters.")

    indicators: list[ScamIndicator] = []
    matched_rules: list[str] = []
    risk_contributions: list[RiskContribution] = []
    score = 0
    for name, reason, weight, patterns in _RULES:
        quotes = _find_matches(patterns, message)
        if quotes:
            matched_rules.append(name)
            score += weight
            risk_contributions.append(
                RiskContribution(
                    rule=name,
                    points=weight,
                    evidence_quotes=quotes,
                    explanation=reason,
                )
            )
            indicators.append(
                ScamIndicator(
                    indicator=name,
                    evidence_quote=quotes[0],
                    explanation=f"{reason} Rule-based weight: {weight} points.",
                    basis="observed",
                )
            )

    if _URGENCY.search(message):
        quote = _URGENCY.search(message).group(0)
        score += 10
        matched_rules.append("Suspicious urgency")
        risk_contributions.append(
            RiskContribution(
                rule="Suspicious urgency",
                points=10,
                evidence_quotes=[quote],
                explanation=(
                    "Urgent language can pressure people to act before verifying a "
                    "request."
                ),
            )
        )
        indicators.append(
            ScamIndicator(
                indicator="Suspicious urgency",
                evidence_quote=quote,
                explanation=(
                    "Urgent language can pressure people to act before verifying a "
                    "request. Rule-based weight: 10 points."
                ),
                basis="observed",
            )
        )

    urls = URLInvestigationAgent().run(message)
    if urls.analyzed_urls:
        indicators.append(
            ScamIndicator(
                indicator="Message contains an embedded URL",
                evidence_quote=urls.analyzed_urls[0],
                explanation=(
                    "Unexpected links should be checked independently. Presence of a "
                    "URL alone is not proof of maliciousness."
                ),
                basis="observed",
            )
        )
    if urls.findings:
        matched_rules.append("Suspicious URL structure")
        score += 15
        risk_contributions.append(
            RiskContribution(
                rule="Suspicious URL structure",
                points=15,
                evidence_quotes=list(
                    dict.fromkeys(item.evidence_quote for item in urls.findings)
                ),
                explanation=(
                    "One or more structural URL signals were found. This rule adds "
                    "15 points once, regardless of the number of findings."
                ),
            )
        )
    for finding in urls.findings:
        indicators.append(
            ScamIndicator(
                indicator=f"URL structure: {finding.indicator}",
                evidence_quote=finding.evidence_quote,
                explanation=finding.explanation,
                basis="observed",
            )
        )

    risk_score = min(score, 100)
    risk_level = (
        "High" if risk_score >= 60 else "Medium" if risk_score >= 30 else "Low"
    )
    category = _category_for(
        message,
        [
            indicator.indicator
            for indicator in indicators
            if indicator.indicator != "Message contains an embedded URL"
        ],
    )
    if category == "job_offer" and (
        "Advance payment request" in matched_rules
        or "Upfront registration or processing fee" in matched_rules
    ):
        indicators.append(
            ScamIndicator(
                indicator="Employment offer requires advance payment",
                evidence_quote="",
                explanation=(
                    "The text combines an employment context with a payment or "
                    "registration-fee request; verify the employer independently."
                ),
                basis="inferred",
            )
        )
    if (
        "Lottery or prize claim" in matched_rules
        and "Advance payment request" in matched_rules
    ):
        indicators.append(
            ScamIndicator(
                indicator="Potential financial deception",
                evidence_quote="",
                explanation=(
                    "The text combines a prize claim with a payment demand. This can "
                    "indicate an advance-fee deception pattern, but intent is not verified."
                ),
                basis="inferred",
            )
        )
    if matched_rules:
        explanations = "; ".join(
            indicator.indicator.lower() for indicator in indicators
        )
        assessment = (
            f"Local rules matched: {explanations}. The score is a provisional "
            "rule-based demonstration score, not a model confidence or a finding "
            "that the message is fraudulent."
        )
    else:
        assessment = (
            "No configured local rule matched this text. This does not establish "
            "that the message or sender is safe."
        )
    assessment += (
        f" Score: {risk_score}/100, capped at 100; provisional levels are Low "
        "(0-29), Medium (30-59), and High (60-100)."
    )
    if urls.findings:
        assessment += " Static URL-structure findings add 15 points total, counted once."

    recommendations = []
    if {"Lottery or prize claim", "Advance payment request"} <= set(matched_rules):
        recommendations.append("Do not send money to claim an unexpected prize.")
    if "Advance payment request" in matched_rules:
        recommendations.append(
            "Do not pay money before independently verifying the promised benefit."
        )
    if "Upfront registration or processing fee" in matched_rules:
        recommendations.append(
            "Do not pay registration fees before independently verifying an employer or offer."
        )
    if {
        "Request for an OTP or verification code",
        "Request for password or banking credentials",
    } & set(matched_rules):
        recommendations.append("Do not share OTPs, passwords, or banking information.")
    if matched_rules:
        recommendations.extend(
            [
                "Verify the organisation using independently obtained official contact information.",
                "Report suspected fraud through your messaging platform or an appropriate official channel.",
            ]
        )
    else:
        recommendations.append(
            "No configured local rule matched. Verify unexpected requests independently and remain cautious."
        )
    if urls.analyzed_urls:
        recommendations.append(
            "Do not open an unexpected link; visit the service through its known official app or website."
        )
    observed_facts = [
        f"Rule-matched excerpt: {item.evidence_quote}"
        for item in indicators
        if item.evidence_quote
    ]

    executed_agents = [
        AgentExecution(
            agent_name="offline_rule_analysis",
            status="completed",
            summary=(
                "Applied deterministic local text-pattern rules. No Gemini model "
                "or embedding model was used."
            ),
            findings=[
                f"{item.indicator}: {item.evidence_quote}"
                for item in indicators
            ],
        ),
        AgentExecution(
            agent_name="url_investigation",
            status="completed" if urls.analyzed_urls else "skipped",
            summary=(
                f"Statically inspected {len(urls.analyzed_urls)} URL(s); no network "
                "requests were made."
                if urls.analyzed_urls
                else "No URL was found; static URL inspection was skipped."
            ),
            findings=[
                f"{item.indicator}: {item.evidence_quote}"
                for item in urls.findings
            ],
        ),
        AgentExecution(
            agent_name="report_assembly",
            status="completed",
            summary=(
                "Assembled the local rule results; no Gemini-powered AI agents were executed."
            ),
        ),
    ]
    risk_factors = [
        f"{item.indicator}: {item.evidence_quote}"
        for item in indicators
        if item.evidence_quote
        and (
            item.indicator in matched_rules
            or item.indicator.startswith("URL structure:")
        )
    ]
    return InvestigationReport(
        investigation_type="message",
        investigation_mode="offline_demo",
        risk_score=float(risk_score),
        risk_level=risk_level,
        category=category,
        summary=f"{OFFLINE_MODE_LABEL}. {assessment}",
        assessment=assessment,
        observed_facts=observed_facts,
        risk_factors=risk_factors,
        risk_contributions=risk_contributions,
        suspicious_indicators=indicators,
        url_indicators=urls.findings,
        url_transport_warnings=urls.transport_warnings,
        recommendations=recommendations,
        analyzed_urls=urls.analyzed_urls,
        url_limitations=urls.limitations,
        knowledge_citations=[],
        executed_agents=executed_agents,
    )

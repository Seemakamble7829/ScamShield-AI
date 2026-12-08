import html
import json
import logging
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from app.config import (
    CHROMA_PATH,
    RETRIEVAL_MAX_DISTANCE,
    STORE_INVESTIGATION_INPUTS,
)
from app.knowledge_base import MAX_DOCUMENT_BYTES, KnowledgeBase
from app.schemas import InvestigationReport, URLInvestigation
from frontend.api_client import APIClientError, ScamShieldAPIClient

MAX_MESSAGE_CHARACTERS = 50_000
RISK_COLORS = {"Low": "#29c78e", "Medium": "#f0ac48", "High": "#ef6475"}
logger = logging.getLogger(__name__)


def _init_state() -> None:
    if "investigation_history" not in st.session_state:
        st.session_state.investigation_history = []
    if "latest_reports_by_mode" not in st.session_state:
        st.session_state.latest_reports_by_mode = {}
    st.session_state.pop("latest_report", None)


def _render_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #0a1018; color: #e7edf5; }
        [data-testid="stHeader"] { background: rgba(10, 16, 24, .92); }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #101a28 0%, #0c131d 100%);
            border-right: 1px solid #233246;
        }
        .block-container { max-width: 1220px; padding-top: 2rem; }
        .hero {
            padding: 1.5rem 1.7rem; border: 1px solid #25364b; border-radius: 18px;
            background: linear-gradient(120deg, #142437 0%, #101a28 60%, #102923 100%);
            margin-bottom: 1.25rem;
        }
        .hero-kicker { color: #55d6a2; font-size: .78rem; font-weight: 700;
            letter-spacing: .14em; text-transform: uppercase; }
        .hero h1 { margin: .35rem 0; color: #f4f7fb; font-size: 2.25rem; }
        .hero p { color: #aab8ca; margin: 0; }
        div[data-testid="stMetric"] {
            background: #111c2a; padding: 1rem; border: 1px solid #25364b;
            border-radius: 14px;
        }
        div[data-testid="stMetricLabel"] { color: #aab8ca; }
        div[data-testid="stMetricValue"] { color: #f4f7fb; }
        .section-card {
            border: 1px solid #25364b; border-radius: 14px; padding: 1rem 1.1rem;
            background: #101a27; margin: .5rem 0;
        }
        .risk-score-card {
            border: 1px solid #34465d; border-radius: 16px; padding: 1.1rem 1.25rem;
            background: linear-gradient(135deg, #142236 0%, #101a27 100%);
        }
        .risk-score-value { font-size: 2.5rem; font-weight: 800; line-height: 1.1; }
        .evidence-card {
            border-left: 3px solid #55d6a2; border-radius: 8px; padding: .8rem 1rem;
            background: #111c2a; margin: .55rem 0;
        }
        .small-note { color: #9aabc0; font-size: .9rem; }
        button[kind="primary"] {
            background: #13a879; border: 0; border-radius: 9px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _risk_color(risk_level: str) -> str:
    return RISK_COLORS.get(risk_level, "#94a3b8")


def _report_category_label(report: InvestigationReport) -> str:
    indicator_names = {item.indicator.casefold() for item in report.suspicious_indicators}
    if report.category == "job_offer" and any(
        ("registration" in item and "fee" in item) or "advance payment" in item
        for item in indicator_names
    ):
        return "Potential Fake Job / Advance Payment Scam"
    if report.category == "lottery_prize":
        return "Lottery / Prize Scam"
    return report.category.replace("_", " ").title()


def render_report(
    report: InvestigationReport,
    widget_scope: str = "current",
    show_completion_status: bool = True,
) -> None:
    """Render a typed investigation report without triggering another analysis."""
    if report.investigation_mode == "offline_demo":
        mode_label = "OFFLINE DEMONSTRATION - RULE-BASED ANALYSIS"
        st.warning(
            f"{mode_label}. "
            "No Gemini model, embeddings, or RAG retrieval were used. "
            "This provisional rule score is not a model confidence."
        )
    elif report.investigation_mode == "live_ai":
        mode_label = "LIVE AI - GEMINI + RAG + MULTI-AGENT"
    else:
        mode_label = "STATIC URL INSPECTION - LOCAL ONLY"
    st.subheader(f"Investigation mode: {mode_label}")
    metadata = []
    if report.investigation_id:
        metadata.append(f"ID: `{report.investigation_id}`")
    if report.timestamp:
        metadata.append(f"Timestamp: {report.timestamp}")
    metadata.append(f"Status: {report.status}")
    st.caption(" · ".join(metadata))
    color = _risk_color(report.risk_level)
    if report.investigation_mode == "offline_demo" and report.risk_score is not None:
        score = max(0, min(100, int(round(report.risk_score))))
        score_column, category_column, severity_column = st.columns([1.25, 1, 1])
        with score_column:
            st.markdown(
                f"""
                <div class="risk-score-card">
                  <div class="small-note">PROVISIONAL RULE SCORE</div>
                  <div class="risk-score-value" style="color:{color}">
                    {score}<span style="font-size:1.15rem;color:#aab8ca"> / 100</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with category_column:
            st.metric("Risk category", _report_category_label(report))
        with severity_column:
            st.metric("Severity", report.risk_level)
        st.progress(
            score,
            text=f"{score}/100 provisional score · {report.risk_level} risk",
        )
        st.caption(
            "This is a transparent heuristic score, not a probability or model confidence."
        )
    st.markdown(
        f"""
        <div class="section-card">
          <span style="color:{color};font-weight:800;letter-spacing:.08em">
            {report.risk_level.upper()} RISK
          </span>
          <span style="color:#aab8ca"> · {html.escape(_report_category_label(report))}</span>
          <p style="color:#e7edf5;margin:.65rem 0 0">{html.escape(report.summary)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Scam classification and assessment")
    st.write(f"**Category:** {_report_category_label(report)}")
    if report.assessment:
        st.write(report.assessment)
    if report.risk_score is not None and report.investigation_mode != "offline_demo":
        score_label = (
            "Risk score"
        )
        st.metric(score_label, f"{report.risk_score:.0f}/100")
    elif report.investigation_mode == "live_ai":
        st.caption("No numeric risk score was produced by the completed workflow.")
    if report.risk_factors:
        st.markdown("**Risk factors**")
        for factor in report.risk_factors:
            st.markdown(f"- {factor}")
    if report.observed_facts:
        st.markdown("**Observed facts**")
        for fact in report.observed_facts:
            st.markdown(f"- {fact}")

    evidence = [
        {
            "Indicator": indicator.indicator,
            "Evidence phrase": indicator.evidence_quote,
            "Basis": indicator.basis,
            "Explanation": indicator.explanation,
        }
        for indicator in report.suspicious_indicators
        if indicator.evidence_quote
    ]
    st.subheader(
        "Detected phrases from the original message"
        if report.investigation_mode == "offline_demo"
        else "Evidence extraction"
    )
    if report.investigation_mode == "offline_demo" and report.risk_contributions:
        phrases = list(
            dict.fromkeys(
                quote
                for contribution in report.risk_contributions
                for quote in contribution.evidence_quotes
            )
        )
        if phrases:
            for phrase in phrases:
                st.markdown(
                    f'<div class="evidence-card"><code>{html.escape(phrase)}</code></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("No exact suspicious phrases were matched.")
    elif evidence:
        st.dataframe(evidence, hide_index=True, width="stretch")
    else:
        st.info("No exact evidence phrases were extracted from the submitted text.")
    st.download_button(
        "Download investigation report",
        data=report.model_dump_json(indent=2),
        file_name=f"scamshield-report-{report.investigation_id or 'session'}.json",
        mime="application/json",
        key=f"download-{widget_scope}-{report.investigation_id or id(report)}",
    )

    left, right = st.columns(2)
    with left:
        if report.investigation_mode == "offline_demo":
            st.subheader("Matched rules and score contributions")
            if not report.risk_contributions:
                st.info("No configured risk rules matched this message.")
            for contribution in report.risk_contributions:
                with st.container(border=True):
                    st.markdown(
                        f"**{contribution.rule}** · **+{contribution.points} points**"
                    )
                    st.write(contribution.explanation)
                    for quote in contribution.evidence_quotes:
                        st.caption(f"Matched phrase: “{quote}”")
            additional_indicators = [
                indicator
                for indicator in report.suspicious_indicators
                if not any(
                    indicator.indicator == contribution.rule
                    or indicator.indicator.startswith("URL structure:")
                    for contribution in report.risk_contributions
                )
                and indicator.indicator != "Message contains an embedded URL"
            ]
            if additional_indicators:
                st.subheader("Additional contextual indicators")
                for indicator in additional_indicators:
                    with st.container(border=True):
                        st.markdown(
                            f"**{indicator.indicator}** · {indicator.basis.title()}"
                        )
                        if indicator.evidence_quote:
                            st.caption(f"Observed excerpt: “{indicator.evidence_quote}”")
                        st.write(indicator.explanation)
        else:
            st.subheader("Suspicious indicators")
            if not report.suspicious_indicators:
                st.info("No clear suspicious indicators were identified in the supplied text.")
            for indicator in report.suspicious_indicators:
                with st.container(border=True):
                    st.markdown(f"**{indicator.indicator}** · {indicator.basis.title()}")
                    if indicator.evidence_quote:
                        st.caption(f"Observed excerpt: “{indicator.evidence_quote}”")
                    st.write(indicator.explanation)

        st.subheader("URL indicators")
        if not report.url_indicators:
            st.info("No static URL warning indicators were found.")
        for indicator in report.url_indicators:
            with st.container(border=True):
                st.markdown(f"**{indicator.indicator}** · {indicator.severity} severity")
                st.code(indicator.evidence_quote, language=None)
                st.write(indicator.explanation)
        if report.url_transport_warnings:
            st.subheader("Transport-security warnings")
            for warning in report.url_transport_warnings:
                with st.container(border=True):
                    st.markdown(f"**{warning.indicator}**")
                    st.code(warning.evidence_quote, language=None)
                    st.write(warning.explanation)
            st.caption(
                "HTTP lacks transport encryption; HTTP by itself does not prove that a URL or message is a scam."
            )

    with right:
        st.subheader("Safety recommendations")
        for recommendation in report.recommendations:
            st.markdown(f"- {recommendation}")

        st.subheader("Knowledge citations")
        if not report.knowledge_citations:
            if report.investigation_mode == "offline_demo":
                st.caption("Knowledge base not used in offline mode. No RAG citations generated.")
            else:
                rag = next(
                    (
                        item
                        for item in report.executed_agents
                        if item.agent_name == "rag_knowledge"
                    ),
                    None,
                )
                if rag and rag.status == "completed":
                    st.caption("No relevant knowledge-base sources were retrieved.")
                elif rag and rag.status == "skipped":
                    st.caption(rag.summary)
                else:
                    st.caption("No relevant knowledge-base sources were retrieved.")
        for citation in report.knowledge_citations:
            st.markdown(
                f"**{citation.reference_id} {citation.source}** · "
                f"chunk {citation.chunk_index + 1} · distance {citation.distance:.3f}"
            )
            if citation.excerpt:
                st.caption(citation.excerpt)

        st.subheader("Five-agent execution monitor")
        if report.investigation_mode == "offline_demo":
            st.info(
                "Gemini: Not used · Embeddings: Not used · RAG: Not used · "
                "AI agents: Not executed"
            )
        for execution in report.executed_agents:
            icon = "✓" if execution.status == "completed" else "—"
            st.markdown(
                f"**{icon} {execution.agent_name.replace('_', ' ').title()}** "
                f"· {execution.status}"
            )
            st.caption(execution.summary)
            for finding in execution.findings:
                st.caption(f"• {finding}")
        if show_completion_status:
            st.success(
                "Offline investigation completed successfully."
                if report.investigation_mode == "offline_demo"
                else "Investigation completed successfully."
            )
        if report.investigation_id:
            st.caption("Completed report saved to local history.")

        if report.analyzed_urls:
            st.subheader("URLs inspected")
            for url in report.analyzed_urls:
                st.code(url, language=None)
        elif report.investigation_type == "message":
            st.caption("No URL was detected in the submitted message.")
        if report.url_limitations:
            st.caption(" ".join(report.url_limitations))
        if report.investigation_mode == "offline_demo":
            with st.expander("Limitations of rule-based analysis"):
                st.write(
                    "This demonstration uses fixed text and URL-structure rules. "
                    "It can miss scams, flag benign wording, and cannot verify the "
                    "sender, claims, destination ownership, or intent. Its score is "
                    "not a probability or a validated model prediction."
                )


def _run_analysis(
    message: str,
    knowledge_enabled: bool,
    top_k: int,
    max_distance: float,
    sources: list[str] | None = None,
    mode: str = "live_ai",
) -> InvestigationReport:
    client = ScamShieldAPIClient()
    if mode == "offline_demo":
        result = client.create_offline_investigation(message)
    elif mode == "live_ai":
        result = client.create_investigation(
            message=message,
            knowledge_enabled=knowledge_enabled,
            top_k=top_k,
            max_distance=max_distance,
            sources=sources,
        )
    else:
        raise ValueError(f"Unsupported investigation mode: {mode}")
    return InvestigationReport.model_validate(result)


def _render_investigation_tab() -> None:
    st.subheader("Message investigation")
    st.write("Inspect a suspicious SMS, email, job offer, or other message.")

    with st.form("investigation_form"):
        investigation_mode = st.radio(
            "Investigation mode",
            options=["Live AI", "Offline Demonstration"],
            horizontal=True,
            help=(
                "Live AI uses Gemini and may consume quota. Offline Demonstration "
                "uses transparent local rules only and makes no AI calls."
            ),
        )
        offline_mode = investigation_mode == "Offline Demonstration"
        if offline_mode:
            st.warning("OFFLINE DEMONSTRATION - RULE-BASED ANALYSIS")
        message = st.text_area(
            "Message content",
            height=190,
            max_chars=MAX_MESSAGE_CHARACTERS,
            placeholder="Paste the message you want ScamShield AI to investigate...",
        )
        knowledge_enabled = st.checkbox(
            "Use the cybersecurity knowledge base",
            help="When selected, the app sends an embedding query to Gemini and adds relevant local sources.",
            disabled=offline_mode,
        )
        selected_sources: list[str] = []
        source_status_error = False
        if knowledge_enabled and not offline_mode:
            try:
                _, indexed_sources = _get_knowledge_base_status()
            except Exception as exc:
                source_status_error = True
                logger.error(
                    "Could not list RAG sources error_type=%s",
                    type(exc).__name__,
                )
                st.error(
                    "Indexed sources could not be verified. RAG is disabled for "
                    "this submission until source status is available."
                )
            else:
                source_chunks = sorted(indexed_sources.items())
                if source_chunks:
                    selected_sources = st.multiselect(
                        "Search only selected indexed sources",
                        options=[source for source, _ in source_chunks],
                        format_func=lambda source: (
                            f"{source} ({dict(source_chunks)[source]} chunks)"
                        ),
                        help=(
                            "Select only cybersecurity reference documents. "
                            "No source is searched unless you select it."
                        ),
                    )
                    st.caption(
                        "Personal or unrelated documents in Chroma are not used "
                        "unless explicitly selected. Existing indexed data is not deleted."
                    )
                else:
                    st.info("No indexed source documents are available for retrieval.")
        with st.expander("Retrieval settings", expanded=False):
            top_k = st.slider("Maximum retrieved chunks", 1, 10, 5)
            max_distance = st.slider(
                "Maximum cosine distance",
                0.0,
                2.0,
                float(RETRIEVAL_MAX_DISTANCE),
                0.05,
                help="Lower values require closer matches. This is a similarity threshold, not a confidence score.",
            )
        submitted = st.form_submit_button(
            "Run investigation",
            type="primary",
            width="stretch",
        )

    if submitted:
        st.session_state.latest_reports_by_mode = {}
        if not message.strip():
            st.error("Enter a message before starting an investigation.")
        elif knowledge_enabled and (
            source_status_error or not selected_sources
        ):
            st.error(
                "Choose at least one verified cybersecurity source before enabling RAG. "
                "No investigation was sent."
            )
        else:
            try:
                selected_mode = "offline_demo" if offline_mode else "live_ai"
                spinner_text = (
                    "Running local rule checks..."
                    if offline_mode
                    else "Running the investigation agents..."
                )
                with st.spinner(spinner_text):
                    report = _run_analysis(
                        message,
                        knowledge_enabled=knowledge_enabled,
                        top_k=top_k,
                        max_distance=max_distance,
                        sources=selected_sources or None,
                        mode=selected_mode,
                    )
                if report.investigation_mode != selected_mode:
                    raise ValueError(
                        "The API report mode did not match the selected mode."
                    )
                st.session_state.latest_reports_by_mode[selected_mode] = report
                st.session_state.latest_report = report
                st.session_state.investigation_history.insert(
                    0,
                    {
                        "investigation_id": report.investigation_id,
                        "timestamp": report.timestamp,
                        "message": message,
                        "risk_level": report.risk_level,
                        "category": report.category,
                        "investigation_mode": report.investigation_mode,
                        "investigation_type": report.investigation_type,
                        "summary": report.summary,
                        "report": report,
                    },
                )
            except APIClientError as exc:
                if exc.error_code == "gemini_quota_exhausted":
                    message_text = (
                        "Gemini quota is exhausted for the configured API key. "
                        "No investigation report was generated or saved."
                    )
                    if exc.retry_after:
                        message_text += f" Provider retry guidance: wait {exc.retry_after} seconds."
                    st.warning(message_text)
                elif exc.error_code in {"gemini_rate_limited", "api_rate_limited"}:
                    message_text = "The request was rate-limited. No report was generated."
                    if exc.retry_after:
                        message_text += f" Retry after {exc.retry_after} seconds."
                    st.warning(message_text)
                elif exc.error_code in {"gemini_upstream_timeout", "upstream_timeout"}:
                    message_text = (
                        "Gemini did not finish the request before its deadline. "
                        "No investigation report was generated or saved."
                    )
                    if exc.retry_after:
                        message_text += f" Provider retry guidance: wait {exc.retry_after} seconds."
                    else:
                        message_text += (
                            " Wait briefly before trying again, or check Gemini "
                            "service status and your request timeout setting."
                        )
                    st.warning(message_text)
                elif exc.error_code == "gemini_authentication_failed":
                    st.error(
                        "Gemini rejected the configured credentials or permissions. "
                        "Check the local API key and Google AI project access; no report was generated."
                    )
                elif exc.error_code == "gemini_unavailable":
                    st.warning(
                        "Gemini is temporarily unavailable. No report was generated; "
                        "you can retry manually later."
                    )
                else:
                    st.error(str(exc))
            except Exception as exc:
                logger.error(
                    "Dashboard could not validate the investigation response "
                    "error_type=%s",
                    type(exc).__name__,
                )
                st.error(
                    "The investigation could not complete because of an "
                    "unexpected client error. Verify API settings and server logs."
                )

    content_retention = (
        "Submitted content is retained in the local database because "
        "SCAMSHIELD_STORE_INVESTIGATION_INPUTS is enabled."
        if STORE_INVESTIGATION_INPUTS
        else "Submitted content is not persisted in the local database by default."
    )
    if offline_mode:
        analysis_note = (
            "Offline Demonstration uses local rules and static URL checks only; "
            "it does not send this message to Gemini or generate knowledge citations."
        )
    else:
        analysis_note = (
            "Live AI sends the message to Gemini. If knowledge retrieval is enabled, "
            "it is also embedded for search; API quota may be used."
        )
    st.caption(
        f"{analysis_note} Links are inspected locally and are not opened. "
        "Completed reports are saved in local SQLite history. "
        f"{content_retention} The browser session history keeps the submitted text "
        "until it is cleared or the session ends."
    )
    report_mode = "offline_demo" if offline_mode else "live_ai"
    latest_report = st.session_state.latest_reports_by_mode.get(report_mode)
    if latest_report is not None:
        render_report(latest_report)


def _render_url_tab() -> None:
    st.subheader("Static URL inspection")
    st.write("Inspect visible URL structure without resolving or opening links.")
    content = st.text_area(
        "URL or message containing URLs",
        key="url_inspection_content",
        height=145,
        max_chars=MAX_MESSAGE_CHARACTERS,
        placeholder="Paste one or more URLs, or a message containing links...",
    )
    if st.button("Inspect URLs", type="primary", key="inspect_urls"):
        if not content.strip():
            st.error("Enter a URL or message to inspect.")
        else:
            try:
                with st.spinner("Inspecting URL structure locally..."):
                    response = ScamShieldAPIClient().create_url_investigation(content)
                result = URLInvestigation.model_validate(response)
                color = _risk_color(result.risk_level)
                st.markdown(
                    f"Static URL assessment: "
                    f"<span style='color:{color};font-weight:800'>"
                    f"{result.risk_level.upper()}</span>",
                    unsafe_allow_html=True,
                )
                if result.analyzed_urls:
                    st.markdown("**URLs found**")
                    for url in result.analyzed_urls:
                        st.code(url, language=None)
                else:
                    st.info("No URLs were detected.")
                for finding in result.findings:
                    with st.container(border=True):
                        st.markdown(f"**{finding.indicator}** · {finding.severity}")
                        st.code(finding.evidence_quote, language=None)
                        st.write(finding.explanation)
                if result.transport_warnings:
                    st.subheader("Transport-security warnings")
                    for warning in result.transport_warnings:
                        with st.container(border=True):
                            st.markdown(f"**{warning.indicator}**")
                            st.code(warning.evidence_quote, language=None)
                            st.write(warning.explanation)
                    st.caption(
                        "HTTP lacks transport encryption; HTTP by itself does not prove that a URL is a scam."
                    )
                if result.analyzed_urls:
                    st.markdown("**Safety recommendation**")
                    st.write(
                        "Do not open an unexpected link. Verify the destination "
                        "independently or visit the service through its known official app or website."
                    )
                st.caption(
                    "These are local structural observations only, not confirmation "
                    "that a URL is malicious or safe."
                )
                st.caption(" ".join(result.limitations))
            except ValueError as exc:
                st.error(f"URL inspection failed: {exc}")
            except APIClientError as exc:
                st.error(f"URL inspection failed: {exc}")


def _get_knowledge_base_status() -> tuple[int, dict[str, int]]:
    knowledge_base = KnowledgeBase()
    try:
        count = knowledge_base.collection.count()
        stored = knowledge_base.collection.get(
            include=["metadatas"],
            limit=max(count, 1),
        )
        sources: dict[str, int] = {}
        for item in stored.get("metadatas", []):
            if item and item.get("source"):
                source = item["source"]
                sources[source] = sources.get(source, 0) + 1
        return count, sources
    finally:
        knowledge_base.close()


def _render_knowledge_tab() -> None:
    st.subheader("Knowledge base")
    st.write("Upload a text or text-based PDF document to index it for source-aware retrieval.")
    uploaded_file = st.file_uploader(
        "Choose a .txt or .pdf file",
        type=["txt", "pdf"],
        max_upload_size=10,
        help="Maximum file size is 10 MiB. Scanned PDFs require OCR and are not supported yet.",
    )

    if uploaded_file is not None:
        st.caption(
            f"Selected: {uploaded_file.name} · {len(uploaded_file.getvalue()):,} bytes. "
            "The original upload is written to a temporary file and removed after ingestion."
        )
        if st.button("Add document to knowledge base", type="primary"):
            if len(uploaded_file.getvalue()) > MAX_DOCUMENT_BYTES:
                st.error("Document exceeds the 10 MiB upload limit.")
            else:
                temp_path = None
                knowledge_base = None
                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=Path(uploaded_file.name).suffix.lower(),
                        delete=False,
                    ) as temp_file:
                        temp_file.write(uploaded_file.getvalue())
                        temp_path = Path(temp_file.name)
                    knowledge_base = KnowledgeBase()
                    with st.spinner("Embedding document chunks with Gemini..."):
                        count = knowledge_base.ingest_file(
                            temp_path,
                            source_name=Path(
                                uploaded_file.name.replace("\\", "/")
                            ).name,
                        )
                    knowledge_base.close()
                    knowledge_base = None
                    st.success(
                        f"Added {count} chunk(s) from {uploaded_file.name}."
                    )
                    try:
                        st.session_state.knowledge_status = (
                            _get_knowledge_base_status()
                        )
                    except Exception as exc:
                        logger.error(
                            "Knowledge base indexed but status refresh failed "
                            "error_type=%s",
                            type(exc).__name__,
                        )
                        st.warning(
                            "The document was indexed, but the status display "
                            "could not refresh. Use Refresh knowledge-base status."
                        )
                except Exception as exc:
                    st.error(f"Document ingestion failed: {exc}")
                finally:
                    if knowledge_base is not None:
                        knowledge_base.close()
                    if temp_path is not None:
                        temp_path.unlink(missing_ok=True)

    st.caption(
        "Ingestion sends document chunks to the configured Gemini embedding model "
        "and may use API quota. Chroma stores the vectors and chunk text locally."
    )

    if st.button("Refresh knowledge-base status", key="refresh_kb"):
        try:
            count, sources = _get_knowledge_base_status()
            st.session_state.knowledge_status = (count, sources)
        except Exception as exc:
            st.error(f"Could not read the local knowledge base: {exc}")

    if "knowledge_status" in st.session_state:
        count, sources = st.session_state.knowledge_status
        metric, location = st.columns(2)
        metric.metric("Indexed chunks", count)
        location.caption(f"Local Chroma directory: `{CHROMA_PATH}`")
        if sources:
            st.markdown("**Indexed source files**")
            for source, chunk_count in sorted(sources.items()):
                st.markdown(f"- `{source}` · {chunk_count} chunks")
        else:
            st.info("No indexed source documents yet.")


def _history_for_dashboard() -> list[dict]:
    try:
        history = ScamShieldAPIClient().list_history(limit=500)
    except APIClientError as exc:
        logger.info("Dashboard history unavailable error_code=%s", exc.error_code)
        history = []
    known_ids = {
        item.get("investigation_id")
        for item in history
        if item.get("investigation_id")
    }
    history.extend(
        item
        for item in st.session_state.investigation_history
        if not item.get("investigation_id")
        or item.get("investigation_id") not in known_ids
    )
    return history


def _history_risk(item: dict) -> str:
    return item.get("risk_category", item.get("risk_level", "Unknown"))


def _history_timestamp(item: dict) -> pd.Timestamp | None:
    value = item.get("timestamp")
    if not value:
        return None
    timestamp = pd.to_datetime(value, errors="coerce", utc=True)
    return None if pd.isna(timestamp) else timestamp


def _render_dashboard_overview() -> None:
    st.subheader("Investigation dashboard")
    st.write(
        "Review completed investigations and start with Live AI or the local-only "
        "Offline Demonstration."
    )
    history = _history_for_dashboard()
    st.caption(
        "Dashboard metrics summarize up to 500 most recent saved reports plus "
        "non-duplicate reports from this browser session."
    )
    risk_counts = {
        level: sum(_history_risk(item) == level for item in history)
        for level in ("High", "Medium", "Low")
    }
    columns = st.columns(4)
    columns[0].metric("Investigations", len(history))
    for column, level in zip(columns[1:], ("High", "Medium", "Low")):
        column.metric(f"{level} risk", risk_counts[level])

    if not history:
        st.info("No completed investigations yet. Run an investigation to populate this dashboard.")
        return

    dated_records = [
        {"Date": timestamp.date(), "Investigations": 1}
        for item in history
        if (timestamp := _history_timestamp(item)) is not None
    ]
    if dated_records:
        trend = (
            pd.DataFrame(dated_records)
            .groupby("Date", as_index=False)["Investigations"]
            .sum()
            .sort_values("Date")
        )
        st.markdown("**Investigation trend**")
        st.line_chart(trend, x="Date", y="Investigations")
    else:
        st.caption("Trend unavailable: stored records have no valid timestamps.")

    st.markdown("**Recent investigations**")
    recent = []
    for item in history[:5]:
        recent.append(
            {
                "Date": item.get("timestamp", "Session only"),
                "Risk": _history_risk(item),
                "Category": (
                    item.get("scam_category")
                    or item.get("category")
                    or "unclear"
                ).replace("_", " ").title(),
                "Mode": item.get("investigation_mode", "session"),
                "Type": item.get("investigation_type", "message"),
            }
        )
    st.dataframe(pd.DataFrame(recent), hide_index=True, width="stretch")


def _render_history_tab(analytics_only: bool = False) -> None:
    st.subheader("Analytics" if analytics_only else "Investigation history")
    if "history_delete_error" in st.session_state:
        st.error(
            "The browser session was cleared, but persistent history could not be "
            f"deleted: {st.session_state.pop('history_delete_error')}"
        )
    session_history = st.session_state.investigation_history
    persistent_history = []
    try:
        persistent_history = ScamShieldAPIClient().list_history(limit=500)
    except APIClientError as exc:
        st.warning(
            "Persistent history is unavailable from the API right now. "
            "Showing this browser session's completed investigations only."
        )
        logger.info("Persistent history unavailable error_code=%s", exc.error_code)
    history = list(persistent_history)
    known_ids = {
        item.get("investigation_id")
        for item in persistent_history
        if item.get("investigation_id")
    }
    history.extend(
        item
        for item in session_history
        if not item.get("investigation_id") or item["investigation_id"] not in known_ids
    )
    if analytics_only:
        st.caption("Analytics summarize up to 500 most recent saved reports.")
        risk_counts = {
            risk: sum(_history_risk(item) == risk for item in history)
            for risk in ("Low", "Medium", "High")
        }
        columns = st.columns(4)
        columns[0].metric("Investigations", len(history))
        for column, risk in zip(columns[1:], ("Low", "Medium", "High")):
            column.metric(f"{risk} risk", risk_counts[risk])
        st.markdown("**Risk distribution**")
        st.bar_chart(
            pd.DataFrame(
                {
                    "Investigations": [
                        risk_counts["Low"],
                        risk_counts["Medium"],
                        risk_counts["High"],
                    ]
                },
                index=["Low", "Medium", "High"],
            ),
            x_label="Risk level",
            y_label="Count",
        )
        if not history:
            st.info("No completed investigations yet; analytics will populate as reports are saved.")
            return

        categories = {}
        modes = {}
        dated_records = []
        for item in history:
            category = (
                item.get("scam_category")
                or item.get("category")
                or "unclear"
            ).replace("_", " ").title()
            mode = item.get("investigation_mode", "unknown").replace("_", " ").title()
            categories[category] = categories.get(category, 0) + 1
            modes[mode] = modes.get(mode, 0) + 1
            timestamp = _history_timestamp(item)
            if timestamp is not None:
                dated_records.append(
                    {"Date": timestamp.date(), "Investigations": 1}
                )

        category_column, mode_column = st.columns(2)
        with category_column:
            st.markdown("**Scam category distribution**")
            st.bar_chart(
                pd.DataFrame(
                    {"Investigations": categories.values()},
                    index=list(categories.keys()),
                ),
                x_label="Category",
                y_label="Count",
            )
        with mode_column:
            st.markdown("**Investigation mode distribution**")
            st.bar_chart(
                pd.DataFrame(
                    {"Investigations": modes.values()},
                    index=list(modes.keys()),
                ),
                x_label="Mode",
                y_label="Count",
            )
        if dated_records:
            trend = (
                pd.DataFrame(dated_records)
                .groupby("Date", as_index=False)["Investigations"]
                .sum()
                .sort_values("Date")
            )
            st.markdown("**Investigation trend**")
            st.line_chart(trend, x="Date", y="Investigations")
        else:
            st.caption("Trend unavailable: stored records have no valid timestamps.")
        return

    if not history:
        st.info("Completed investigations will appear here.")
        return

    st.markdown("**Recent investigations**")
    for index, item in enumerate(history):
        risk = item.get("risk_category", item.get("risk_level", "Low"))
        category = item.get("scam_category") or item.get("category") or "unclear"
        report_data = item.get("report_data")
        report = item.get("report")
        content = item.get("submitted_content") or item.get("message")
        report_summary = (
            report_data.get("summary", "Static URL inspection completed.")
            if isinstance(report_data, dict)
            else (report.summary if report is not None else "Completed investigation.")
        )
        content_label = (
            content[:72] if content else "Submitted content not retained"
        )
        with st.expander(
            f"{risk} · {str(category).replace('_', ' ').title()} · {content_label}"
        ):
            st.caption(item.get("timestamp", "Session-only record"))
            st.write(report_summary)
            if report_data is not None:
                st.download_button(
                    "Download report",
                    data=json.dumps(report_data, indent=2, ensure_ascii=False),
                    file_name=f"scamshield-report-{item['investigation_id']}.json",
                    mime="application/json",
                    key=(
                        f"history-download-"
                        f"{item.get('investigation_id') or f'session-{index}'}"
                    ),
                )
                if item.get("investigation_type") == "message":
                    render_report(
                        InvestigationReport.model_validate(report_data),
                        widget_scope=(
                            f"history-{item.get('investigation_id') or f'session-{index}'}"
                        ),
                        show_completion_status=False,
                    )
                else:
                    st.json(report_data)
            elif report is not None:
                render_report(
                    report,
                    widget_scope=(
                        f"history-{item.get('investigation_id') or f'session-{index}'}"
                    ),
                    show_completion_status=False,
                )
            if item.get("investigation_id") and st.button(
                "Delete this investigation",
                key=f"delete-history-{item['investigation_id']}",
            ):
                try:
                    deleted = ScamShieldAPIClient().delete_history(
                        item["investigation_id"]
                    )
                    if not deleted:
                        st.error("The investigation was not found in persistent history.")
                        continue
                    st.session_state.investigation_history = [
                        entry
                        for entry in st.session_state.investigation_history
                        if entry.get("investigation_id") != item["investigation_id"]
                    ]
                    st.success("Investigation deleted.")
                    st.rerun()
                except APIClientError as exc:
                    st.error(f"Could not delete the investigation: {exc}")

    if st.button("Delete all saved history and clear session"):
        try:
            ScamShieldAPIClient().delete_all_history()
        except APIClientError as exc:
            st.session_state.history_delete_error = str(exc)
        st.session_state.investigation_history.clear()
        st.session_state.latest_reports_by_mode.clear()
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="SCAMSHIELD AI",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_state()
    _render_styles()

    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">AI-powered threat awareness</div>
          <h1>SCAMSHIELD AI</h1>
          <p>AI-Powered Scam Detection, Investigation and Risk Assessment.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "Live AI investigations may send submitted messages to Gemini. Knowledge "
        "indexing and retrieval may use additional API quota. Offline Demonstration "
        "uses only local rules. URL checks are static and never open links or send "
        "them to external reputation services."
    )

    with st.sidebar:
        st.markdown("### Investigation workspace")
        st.caption("Message analysis · URL inspection · Local knowledge base")
        try:
            health = ScamShieldAPIClient().health_check()
            st.success(f"Backend connected · {health.get('service', 'API')}")
        except APIClientError:
            st.error("Backend unavailable")
        st.markdown("---")
        st.caption("Use this tool as decision support, not as proof that a sender or link is safe.")

    tabs = st.tabs(
        [
            "Dashboard",
            "Message Investigation",
            "URL Investigation",
            "Knowledge Base",
            "History",
            "Analytics",
        ]
    )
    with tabs[0]:
        _render_dashboard_overview()
    with tabs[1]:
        _render_investigation_tab()
    with tabs[2]:
        _render_url_tab()
    with tabs[3]:
        _render_knowledge_tab()
    with tabs[4]:
        _render_history_tab()
    with tabs[5]:
        _render_history_tab(analytics_only=True)


if __name__ == "__main__":
    main()

# ScamShield AI

ScamShield AI is a local development application for reviewing suspicious
messages with Gemini, static URL analysis, optional retrieval from a local
knowledge base, a five-agent LangGraph workflow, FastAPI, and a Streamlit
dashboard. It is decision support, not proof that a message, sender, or link is
safe.

## Architecture

```text
Streamlit dashboard -> frontend API client -> FastAPI -> LangGraph agents
                                             |-> SQLite history
                                             |-> local Chroma knowledge base
```

The workflow performs static URL inspection, optional RAG retrieval, Gemini
message analysis, deterministic risk aggregation, and report generation. Only
validated completed reports are saved. Failed investigations are recorded
separately without saving submitted content or a fabricated report. The API
returns the actual validated report; unavailable model results are errors.

## Features and technology

- Python, FastAPI, Pydantic, HTTPX, and Streamlit.
- Gemini generation and embeddings with bounded request timeouts and disabled
  SDK retries.
- LangGraph orchestration for five agents with explicit execution records,
  failure propagation, and bounded retry behavior for transient provider errors.
- ChromaDB retrieval with source citations and a retrieval evaluation module.
- SQLite persistence for completed message and static URL investigations.
- Streamlit investigation history, analytics, risk cards, citations, agent
  execution details, backend health status, and JSON report downloads.
- Dashboard summary and analytics charts use saved history records; Knowledge
  Base status reports actual Chroma chunk counts per indexed source.
- Local CSV/JSONL classification and retrieval evaluation tools.
- Automated tests mock Gemini and embeddings; they do not consume live quota.

## Project layout

```text
app/                 API, configuration, Gemini, RAG, agents, workflow, history, evaluation
frontend/            Streamlit-to-FastAPI HTTP client
tests/               Mocked unit and integration tests
data/chroma/         Local persistent Chroma database (ignored by Git)
data/investigations.sqlite3
                     Local investigation history (ignored by Git)
dashboard.py         Streamlit application
main.py              CLI tools
API.md               API and local startup instructions
```

## Installation and environment

From the project directory in PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` locally and set `GEMINI_API_KEY` from Google AI Studio. Do not
commit `.env`, paste its contents into chat, or expose the unauthenticated API
to a public network.

Model identifiers are centralized in `.env` / `app/config.py`. Defaults are
`gemini-3.8-flash` for text generation and `gemini-embedding-001` for embeddings.
Model availability, billing, and quota depend on the Google AI project linked
to the key. Tests do not make live Gemini calls.

### Environment variables

| Variable | Default | Purpose |
|---|---:|---|
| `GEMINI_API_KEY` | unset | Gemini credential, kept only in the local environment |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Generation model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `GEMINI_REQUEST_TIMEOUT_MS` | `20000` | Generation and embedding request timeout |
| `GEMINI_RETRY_MAX_WAIT_SECONDS` | `30` | Maximum provider-directed delay before one transient retry |
| `RETRIEVAL_MAX_DISTANCE` | `0.75` | Chroma cosine-distance cutoff |
| `SCAMSHIELD_API_URL` | `http://127.0.0.1:8000` | Dashboard API address |
| `SCAMSHIELD_API_CONNECT_TIMEOUT_SECONDS` | `3` | Dashboard API connection timeout |
| `SCAMSHIELD_API_READ_TIMEOUT_SECONDS` | `100` | Dashboard API response timeout |
| `SCAMSHIELD_API_MAX_BODY_BYTES` | `262144` | Maximum HTTP request body |
| `SCAMSHIELD_API_RATE_LIMIT_REQUESTS` | `30` | Requests per client IP in the configured window |
| `SCAMSHIELD_API_RATE_LIMIT_WINDOW_SECONDS` | `60` | API rate-limit window |
| `SCAMSHIELD_API_ALLOWED_ORIGINS` | `http://127.0.0.1:8501,http://localhost:8501` | Explicit CORS allowlist; `*` is rejected |
| `SCAMSHIELD_HISTORY_DATABASE` | `data/investigations.sqlite3` | SQLite file; relative paths resolve from project root |
| `SCAMSHIELD_STORE_INVESTIGATION_INPUTS` | `false` | Opt in to storing submitted messages/URLs in history |

## Run locally

Run the API from the project directory in one PowerShell terminal. Keep the
host bound to loopback:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Run the dashboard in another terminal:

```powershell
.\venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

- Dashboard: <http://127.0.0.1:8501>
- Health check: <http://127.0.0.1:8000/health>
- API documentation: <http://127.0.0.1:8000/docs>

The health indicator checks API responsiveness only; it does not call Gemini.
An investigation may use Gemini quota. A provider quota response is shown as a
warning, includes retry information when provided, and is not automatically
retried.

### Offline demonstration mode

The dashboard offers an **Offline Demonstration** mode for deterministic,
local-only demonstrations when Gemini is unavailable or quota is exhausted.
Live and offline analysis use separate endpoints:
`POST /api/v1/investigations` runs Live AI, while
`POST /api/v1/offline-investigations` runs only local rules. The offline route
cannot dispatch to the AI workflow.

Offline mode applies explicit text-pattern rules and local static URL-structure
checks. Its score applies one weight per matching rule: prize/lottery claim +20,
advance payment +30, registration fee +25, unusually high job earnings +20,
urgency +10, credential/OTP request +30, and suspicious URL structure +15.
Scores are capped at 100; provisional levels are Low (0-29), Medium (30-59),
and High (60-100). These heuristics are not validated fraud probabilities.
Offline analysis does not call Gemini, create embeddings, query Chroma/RAG, or
generate citations. Reports label the mode and only claim checks that ran.
Reports show each matched rule, its single score contribution, and exact
matched phrases. HTTP is shown as a separate transport-security warning; HTTP
alone does not prove a scam or add to the offline scam-risk score. Absence of a
matched rule does not mean the message is safe.

When Live AI RAG is enabled, the dashboard requires explicit selection of
indexed source files. This avoids silently searching every local document;
existing Chroma data is preserved.

## Investigation history and privacy

SQLite stores completed, validated reports with an ID, UTC timestamp,
investigation type, risk/category fields, nullable risk score, status, and
report JSON. A report's risk score stays `null` because the current workflow
does not calculate one. Submitted content is excluded by default. Set
`SCAMSHIELD_STORE_INVESTIGATION_INPUTS=true` only when retaining the source
message or URL is appropriate for the local environment. Failed runs are
recorded in a separate table with request ID and error type only.
The Streamlit browser session still keeps session-history text until it is
cleared or the session ends.

History endpoints support listing, retrieving, and deleting completed reports.
Requests with the same valid `X-Request-ID` replay an existing completed report
instead of adding a duplicate. The SQLite database is local and ignored by Git;
it is not an encrypted or tamper-evident audit store.

## Knowledge base

Use the dashboard's Knowledge Base tab or CLI to add supported `.txt` and
text-based `.pdf` documents:

```powershell
.\venv\Scripts\python.exe main.py --ingest .\data\fraud_prevention_basics.txt
```

Ingestion sends document chunks to Gemini for embeddings and stores vectors
locally in Chroma. Retrieval may also call Gemini to embed a query. These
operations consume quota. Scanned PDFs requiring OCR are not supported.

## Evaluation

`app.evaluation` loads labeled classification cases from CSV or JSONL and
computes risk accuracy, macro precision/recall/F1, and a confusion matrix;
it also reports scam-category accuracy and macro metrics/confusion matrix.
`app.retrieval_evaluation` loads relevance-labeled query cases and computes
source-level Precision@k, Recall@k, and Mean Reciprocal Rank. Both evaluators
accept prediction/search callables, so tests and local evaluations can use
mocked responses without network calls.

Example dataset columns/fields:

- Classification: `text`, `risk_label`, `category_label`.
- Retrieval: `query`, `relevant_sources` (semicolon-delimited in CSV; list in
  JSONL).

No model-performance result is included or claimed here. Reported metrics are
measured only when the evaluator is run against a real labeled dataset and
predictions.

## Testing

Run the complete test suite:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests
```

Tests use mocked provider/model outputs and local temporary SQLite databases.
They cover provider error mapping and quota behavior, API limits and validation,
history persistence/retrieval/deletion, dashboard error and download states,
workflow retries, and evaluation metrics. Passing these tests does not establish
live Gemini availability or model accuracy.

## Security and known limitations

- Keep Uvicorn on `127.0.0.1`; do not bind to `0.0.0.0` or deploy publicly.
- The API has no authentication. Its process-local rate limiter is intended for
  local development and is not sufficient protection for a public service or a
  multi-worker deployment.
- CORS is restricted to configured origins. CORS is not authentication.
- Request bodies are size-limited; message and URL text, source names, and
  retrieval settings are schema-validated. Validation and server errors do not
  echo full submitted input.
- Logs include request IDs and stage/error metadata, not complete messages,
  URLs, or API keys. Provider messages are bounded and common credential forms
  are redacted.
- Submitted messages and retrieved documents are untrusted. Evidence and
  citations are validated against supplied content/context; model statements
  are not independently verified facts.
- URL analysis is local and structural only. It does not open, resolve, fetch,
  or establish reputation/safety.
- Local SQLite history is not encrypted. Submitted content storage is disabled
  by default; Streamlit session history keeps input until cleared or the
  session ends, and report data may still contain model-generated excerpts.
- Gemini behavior depends on network access, model availability, credentials,
  and quota. A quota-exhausted request is not retried and does not create a
  report.

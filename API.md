# ScamShield AI API

The API is for local development and must remain bound to loopback:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs> for OpenAPI documentation. `GET /health`
checks process responsiveness only; it does not call Gemini.

## Architecture

`Streamlit -> frontend/api_client.py -> FastAPI -> LangGraph -> five agents`

The workflow does static URL inspection, optional Chroma retrieval, Gemini
message analysis, risk aggregation, and report generation. Only valid completed
results are persisted. Gemini or retrieval failures return an error; they are
never replaced with a successful-looking report.

## Endpoints

### `GET /health`

Returns `{"status":"ok","service":"scamshield-ai"}`.

### `POST /api/v1/investigations`

Runs a message investigation. This endpoint may call Gemini and use quota.

```json
{
  "message": "Your account will be suspended. Verify your password at https://example.invalid",
  "knowledge_enabled": false,
  "top_k": 5,
  "max_distance": 0.75,
  "sources": []
}
```

- `message`: required, 1-50,000 characters, not whitespace-only.
- `knowledge_enabled`: optional boolean, default `false`.
- `top_k`: optional integer, 1-20, default `5`.
- `max_distance`: optional cosine distance, 0-2.
- `sources`: optional list of at most 20 unique source filenames.

Returns the validated investigation report plus `investigation_id`, UTC
`timestamp`, `investigation_type`, `status`, and nullable `risk_score`.
`risk_score` is `null` because the current workflow does not calculate one.
The response includes `X-Request-ID` and `X-Investigation-ID` headers.

### `POST /api/v1/offline-investigations`

Runs deterministic local rules and static URL-structure checks. This separate
route never invokes Gemini, embeddings, ChromaDB, RAG, or LangGraph. Request:

```json
{
  "message": "YOU WON PRICE POOL 3000 TO GET 2000 YOU HAVE TO PAY"
}
```

The report is explicitly labeled `offline_demo`. Its provisional score applies
one weight per matching rule: prize/lottery claim +20, advance payment +30,
registration fee +25, unusually high job earnings +20, urgency +10,
credential/OTP request +30, and any detected suspicious URL structure +15.
The score is capped at 100; levels are Low (0-29), Medium (30-59), and High
(60-100). These are demonstration heuristics, not validated fraud probabilities.
Multiple matched patterns within one rule do not multiply that rule's weight.
The response includes `risk_contributions` with each matched rule, its single
point contribution, exact matched phrases, and explanation. `url_indicators`
contains suspicious URL-structure signals; `url_transport_warnings` is separate.
An HTTP URL alone is a transport-security warning and does not increase the
scam-risk score or prove malicious intent.

### `POST /api/v1/url-investigations`

Statically inspects a `content` string for URL structure. URLs are not
resolved, opened, or sent to external reputation services. Successful
investigations are also stored in history. Suspicious structure appears in
`findings`; lack of HTTPS appears separately in `transport_warnings` and does
not by itself raise the scam-risk classification.

### `GET /api/v1/history?limit=100&offset=0`

Lists completed, validated investigations. `limit` is 1-500; `offset` is
non-negative. Each record includes its ID, timestamp, type, optional submitted
content, risk category, nullable risk score, optional scam category, status,
and report JSON.

### `GET /api/v1/history/{investigation_id}`

Returns one completed report or `404` if it is not present.

### `DELETE /api/v1/history/{investigation_id}`

Deletes one completed report and returns `{"deleted":true}`, or `404` if
missing.

### `DELETE /api/v1/history`

Deletes all completed history and returns `{"deleted_count":N}`. Failure
records are separate and are not exposed as completed reports.

## Errors and provider quota

Errors use a structured `detail` object where applicable, with a stable `code`,
safe message, and request ID. Validation responses omit submitted input.

| Condition | HTTP status | Behavior |
|---|---:|---|
| Invalid request | 422 | No investigation starts |
| Request body over configured cap | 413 | Body rejected before JSON parsing |
| API client rate limit | 429 | `api_rate_limited`; includes `Retry-After` |
| Gemini quota exhausted / provider rate limit | 429 | `gemini_quota_exhausted` or `gemini_rate_limited`; no quota retry |
| Gemini authentication/permission failure | 502 | `gemini_authentication_failed` |
| Gemini unavailable | 503 | `gemini_unavailable`; retry guidance is forwarded if supplied |
| Gemini deadline exceeded | 504 | `gemini_upstream_timeout`; dashboard shows a timeout warning |
| Other Gemini upstream error | 502 | Safe provider status and message |
| AI request timeout | 504 | No report is fabricated |

One retry may occur for a transient provider 5xx failure. If Gemini supplies a
retry delay, the workflow waits that exact delay only when it is within
`GEMINI_RETRY_MAX_WAIT_SECONDS`; a longer delay is returned to the caller as
`Retry-After` instead of being ignored. HTTP status 429 is never retried.

All responses include `X-Request-ID`. The API does not log complete submitted
messages, URLs, or API keys. Provider error text is bounded and common
credential patterns are redacted.

## Security and local configuration

- Keep the server on `127.0.0.1`; do not bind publicly.
- There is no API authentication. Do not expose this development API publicly.
- The process-local, per-IP rate limiter defaults to 30 API requests per 60
  seconds. It is not a distributed limiter and is not public-deployment
  protection.
- Request bodies default to a 256 KiB cap. Pydantic also validates message/url
  character lengths, retrieval settings, and source names.
- CORS allows only `SCAMSHIELD_API_ALLOWED_ORIGINS` (default
  `http://127.0.0.1:8501,http://localhost:8501`). Wildcard origins are rejected.
- `SCAMSHIELD_HISTORY_DATABASE` selects the local SQLite database. Relative
  paths resolve from the project directory.
- `SCAMSHIELD_STORE_INVESTIGATION_INPUTS` defaults to `false`. When enabled,
  original message/URL content is persisted locally; reports are saved either
  way. SQLite data is not encrypted.
- Streamlit session history keeps submitted text in session memory until the
  user clears that session history or the session ends.
- Request IDs are idempotency keys for completed investigation responses:
  reusing a request ID returns the saved report instead of inserting a duplicate.

## Streamlit dashboard

Run the API and dashboard in separate PowerShell terminals:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

```powershell
.\venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

The dashboard uses configurable connection/read timeouts, displays backend
health and API failures, shows a specific warning for Gemini quota exhaustion,
and stops the loading state on all outcomes. Completed reports are saved in
SQLite and can be retrieved, downloaded as JSON, or deleted. Submitted content
is not persisted by default. Investigation and optional RAG embedding calls
may consume Gemini quota.
The dashboard requires explicit source selection before RAG retrieval and
displays source/chunk counts from Chroma metadata without reading document text.

Select **Offline Demonstration** in the investigation mode control to run local
rules without Gemini or RAG. The report is explicitly labeled and shows a
provisional rule score where available; it is not an AI result.

## Database structure

The `investigations` table stores:

- `investigation_id` (primary key), `timestamp`, `investigation_type`
- `submitted_content` (nullable and privacy-controlled)
- `risk_category`, `risk_score` (nullable), `scam_category` (nullable)
- `status` constrained to `completed`, and serialized `report_data`

The `investigation_failures` table stores only investigation ID, timestamp,
type, request ID, and error type. Failed investigations do not appear in
completed history and never contain generated report data.

## Evaluation

`app.evaluation` loads local CSV/JSONL classification datasets and reports
accuracy, macro precision/recall/F1, confusion matrices, and scam-category
metrics. `app.retrieval_evaluation` loads local relevance-labeled query datasets
and reports Precision@k, Recall@k, and Mean Reciprocal Rank. Both accept
prediction/search callables and can run with mocks; neither makes a live model
call by itself. No measured model-performance results are asserted until a
labeled dataset is evaluated.

## Tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests
```

The test suite mocks Gemini and embedding responses and uses temporary SQLite
databases. It does not consume live provider quota or prove external model
availability.

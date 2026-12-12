# Agentic Enterprise RAG

> This is my personal project.

**Agentic Enterprise RAG** is a complete, self-hostable Retrieval-Augmented Generation (RAG) platform for asking questions about private documents. It combines hybrid search, document-level access control, answer citations, a tool-using agent, multi-agent research, caching, API keys, observability, evaluation, and optional fine-tuning.

The project is designed to run locally with SQLite and offline models, or in production with PostgreSQL/pgvector, Gemini, Docker, and Supabase or Render.

<img width="2720" height="1530" alt="image" src="https://github.com/user-attachments/assets/8b3a08d3-d36d-4c73-85d0-9a80ddf56d92" />


## Table of contents

- [What you can do](#what-you-can-do)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Quick start: Docker](#quick-start-docker)
- [Quick start: Python](#quick-start-python)
- [Using the web application](#using-the-web-application)
- [Using the API](#using-the-api)
- [Ingesting documents](#ingesting-documents)
- [Document access control](#document-access-control)
- [Command-line guide](#command-line-guide)
- [Configuration](#configuration)
- [Retrieval modes](#retrieval-modes)
- [Agent and multi-agent modes](#agent-and-multi-agent-modes)
- [Evaluation and quality gates](#evaluation-and-quality-gates)
- [Observability](#observability)
- [Production deployment](#production-deployment)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)

## What you can do

- **Grounded chat:** Answer questions using retrieved document passages.
- **Citation-backed responses:** Every answer can include source document IDs and passages.
- **Honest refusals:** The system refuses when the retrieved evidence is insufficient.
- **Hybrid retrieval:** Combine vector similarity and BM25 keyword search.
- **Document access control:** Restrict documents and API keys by access groups.
- **Conversation memory:** Follow-up questions are rewritten as standalone questions.
- **Semantic cache:** Reuse answers for repeated or paraphrased questions.
- **Tool-using agent:** Search documents, read files, or perform calculations.
- **Multi-agent research:** Run supervisor, researcher, analyst, and critic roles.
- **Secure API:** Use bearer API keys, role checks, rate limits, and budgets.
- **Evaluation:** Run a deterministic offline quality gate before deployment.
- **Fine-tuning support:** Build retrieval and supervised fine-tuning datasets.
- **Monitoring:** Export Prometheus metrics and trace application operations.

## How it works

```mermaid
flowchart LR
    A[Markdown or text documents] --> B[Redaction]
    B --> C[Chunking]
    C --> D[Embedding]
    D --> E[(SQLite or pgvector)]

    F[User question] --> G[API key check]
    G --> H[Question guard and PII redaction]
    H --> I[Rewrite and cache check]
    I --> J[Hybrid retrieval]
    J --> K[Access-filtered passages]
    K --> L[Corrective RAG graph]
    L --> M[LLM generation]
    M --> N[Cited answer or refusal]
```

The basic request flow is:

1. An API key identifies the caller and its access groups.
2. The question is checked for unsafe prompt injection and excessive PII or length.
3. The system rewrites follow-up questions using conversation context.
4. Relevant passages are retrieved from the local or PostgreSQL store.
5. Documents outside the caller's access groups are removed.
6. The RAG graph checks whether there is enough supporting evidence.
7. The answer is generated with citations, or the system refuses to answer.
8. The response, usage, and optional feedback are recorded.

## Tech stack

| Area | Technology |
| --- | --- |
| Language | Python 3.12 |
| Configuration | Pydantic settings and environment variables |
| API | FastAPI and Uvicorn |
| Web UI | Streamlit |
| Local database | SQLite |
| Production database | PostgreSQL with pgvector |
| Embeddings | Offline hashing, Gemini, or local Sentence Transformers |
| Generation | Fake/offline, Gemini, or OpenAI-compatible local endpoints |
| Retrieval | Dense vector search, BM25, and hybrid MMR |
| CLI | Click |
| Containers | Docker and Docker Compose |
| Cloud | Supabase and Render |
| Evaluation | Custom golden-set regression gate and RAGAS export support |
| Fine-tuning | Datasets, PEFT, TRL, and Accelerate |

## Quick start: Docker

Docker Compose is the easiest complete setup. It starts PostgreSQL/pgvector, the API, and the Streamlit UI.

### 1. Requirements

- Docker
- Docker Compose
- Git

### 2. Clone the project

```bash
git clone https://github.com/kaviyarasan-R-K/agentic-rag.git
cd agentic-rag
```

### 3. Create the environment file

```bash
cp .env.example .env
```

Open `.env` and set at least:

```dotenv
POSTGRES_PASSWORD=replace-with-a-long-local-password
ERAG_BOOTSTRAP_ADMIN_KEY=rk_replace-with-a-random-key
ERAG_EMBEDDING_PROVIDER=hashing
ERAG_EMBEDDING_DIM=768
ERAG_LLM_ORDER=fake
GEMINI_API_KEY=
```

Generate a strong key:

```bash
python -c "import secrets; print('rk_' + secrets.token_urlsafe(32))"
```

The bootstrap key becomes the first admin key. Keep it private and do not commit `.env`.

### 4. Start the stack

```bash
docker compose up --build
```

Open:

- Streamlit UI: http://localhost:8501
- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/healthz
- Readiness check: http://localhost:8000/readyz

Enter the bootstrap key in the Streamlit sidebar.

### 5. Ingest the included sample documents

In another terminal, run:

```bash
docker compose exec api agentic_enterprise_rag init-db
docker compose exec api agentic_enterprise_rag ingest sample/docs
```

The sample set contains documents for testing public and restricted access.

### 6. Ask a question

```bash
curl -X POST http://localhost:8000/v1/chat \
  -H "Authorization: Bearer YOUR_BOOTSTRAP_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many times does Quillstream retry a failed write?"}'
```

Stop the stack with:

```bash
docker compose down
```

To remove the PostgreSQL volume and start with an empty database:

```bash
docker compose down -v
```

## Quick start: Python

Use this method for development or direct CLI access.

### 1. Requirements

- Python 3.12 or newer
- `pip`
- Optional: `uv`

### 2. Create an environment

```bash
git clone https://github.com/kaviyarasan-R-K/agentic-rag.git
cd agentic-rag

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[serve,ui,gemini,pdf,dev]"
```

Windows PowerShell activation:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -e ".[serve,ui,gemini,pdf,dev]"
```

### 3. Initialize and run

For the simplest offline setup, no API key is required for the local hashing and fake-model providers:

```bash
export ERAG_EMBEDDING_PROVIDER=hashing
export ERAG_EMBEDDING_DIM=768
export ERAG_LLM_ORDER=fake
export ERAG_BOOTSTRAP_ADMIN_KEY="rk_$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"

agentic_enterprise_rag init-db
agentic_enterprise_rag ingest sample/docs
agentic_enterprise_rag ask "What Python version does Quillstream require?"
```

Start the API:

```bash
agentic_enterprise_rag serve
```

In a second terminal, start the UI:

```bash
source .venv/bin/activate
export ERAG_API_URL=http://localhost:8000
streamlit run ui/streamlit_app.py --server.port 8501
```

By default the local database is stored in `data/erag.db`.

## Using the web application

The Streamlit UI has tabs for:

| Tab | Purpose |
| --- | --- |
| Chat | Ask grounded questions and view citations and retrieved passages |
| Search | Search with hybrid, vector, or BM25 mode |
| Agent | Run a tool-using agent |
| Multi-agent | Run the supervisor/research/analyst/critic workflow |
| Documents | View or upload Markdown and text documents |
| Admin | View stats, audit events, and create API keys |

Paste an API key into the sidebar. Viewer keys can chat and search; editor keys can upload documents; admin keys can manage keys, audit logs, and re-embedding.

## Using the API

All data endpoints require:

```text
Authorization: Bearer <API_KEY>
```

Create a key with the bootstrap admin key:

```bash
curl -X POST http://localhost:8000/v1/keys \
  -H "Authorization: Bearer YOUR_BOOTSTRAP_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"role":"viewer","groups":[],"label":"local viewer"}'
```

Save the returned key immediately. It is shown once.

### Chat

```bash
curl -X POST http://localhost:8000/v1/chat \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How do I authenticate requests?",
    "top_k": 4,
    "use_cache": true
  }'
```

To keep conversation context:

```json
{
  "question": "What are the default delays?",
  "conversation_id": "CONVERSATION_ID_FROM_PREVIOUS_RESPONSE"
}
```

### Search

```bash
curl -X POST http://localhost:8000/v1/search \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query":"retry failed write","mode":"hybrid","top_k":6}'
```

Supported modes are `hybrid`, `vector`, and `bm25`.

### Add documents

```bash
curl -X POST http://localhost:8000/v1/documents \
  -H "Authorization: Bearer YOUR_ADMIN_OR_EDITOR_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "documents":[
      {
        "source":"handbook.md",
        "title":"Employee Handbook",
        "text":"# Time off\nEmployees receive 20 paid days per year.",
        "access":["staff","hr"]
      }
    ],
    "prune":false
  }'
```

Open `/docs` for request and response schemas for every endpoint.

## Ingesting documents

### From a folder

Put Markdown or text files in a folder, then run:

```bash
agentic_enterprise_rag ingest path/to/documents
```

The ingester:

1. Reads `.md` and `.txt` files.
2. Applies access rules from front matter.
3. Redacts configured secrets and PII.
4. Splits the text into overlapping chunks.
5. Embeds the chunks.
6. Stores new chunks and updates changed documents.
7. Skips unchanged documents.

Example front matter:

```markdown
---
access: hr, staff
title: Compensation Guide
---

# Compensation

...
```

An empty `access` list means the document is public within the tenant.

To remove documents that are no longer present in the folder:

```bash
agentic_enterprise_rag ingest path/to/documents --prune
```

Use `--prune` carefully. It deletes tenant documents not included in the supplied directory.

### Upload to a deployed API

```bash
ERAG_URL=https://your-api.example.com \
ERAG_ADMIN_KEY=rk_your_admin_key \
python scripts/ingest_remote.py sample/docs
```

Add `--prune` to remove remote documents missing from the supplied folder.

## Document access control

Access is enforced at both document listing and retrieval time.

- A key has a role and a set of access groups.
- A document can have no groups (tenant-public) or one or more groups.
- A caller can only retrieve documents it is allowed to read.
- Restricted passages are excluded before answer generation.
- Cache entries are isolated by caller access groups.

Create a restricted key:

```bash
curl -X POST http://localhost:8000/v1/keys \
  -H "Authorization: Bearer YOUR_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"role":"viewer","groups":["hr","staff"],"label":"HR viewer"}'
```

The CLI equivalent is:

```bash
agentic_enterprise_rag key create --role viewer --groups hr,staff --label "HR viewer"
```

## Command-line guide

| Command | What it does |
| --- | --- |
| `agentic_enterprise_rag init-db` | Initialize the database and verify configuration |
| `agentic_enterprise_rag ingest DIRECTORY` | Ingest a folder |
| `agentic_enterprise_rag ingest DIRECTORY --prune` | Ingest and remove missing tenant documents |
| `agentic_enterprise_rag reembed` | Re-embed every chunk using the configured provider |
| `agentic_enterprise_rag ask "question"` | Ask one question in the terminal |
| `agentic_enterprise_rag ask "question" --groups hr,staff` | Ask as a caller in specific groups |
| `agentic_enterprise_rag agent "task"` | Run the tool-using agent |
| `agentic_enterprise_rag research "question"` | Run the multi-agent research flow |
| `agentic_enterprise_rag key create --role viewer` | Create a viewer API key |
| `agentic_enterprise_rag serve` | Start the FastAPI server |
| `agentic_enterprise_rag mcp` | Start the MCP server |
| `agentic_enterprise_rag ci` | Run the evaluation regression gate |
| `agentic_enterprise_rag migration` | Print the PostgreSQL migration SQL |
| `agentic_enterprise_rag maintenance` | Run retention and cache maintenance |
| `agentic_enterprise_rag demo` | Demonstrate major platform behaviors |

Fine-tuning commands:

```bash
agentic_enterprise_rag finetune build-data
```

This writes JSONL datasets beneath `data/finetune/`.

## Configuration

Copy `.env.example` to `.env`, or export environment variables in the shell. Variables use the `ERAG_` prefix.

### Core settings

| Variable | Default | Description |
| --- | --- | --- |
| `ERAG_DATABASE_URL` | empty | PostgreSQL/Supabase URL; empty uses SQLite |
| `ERAG_SQLITE_PATH` | `data/erag.db` | Local SQLite database path |
| `ERAG_BOOTSTRAP_ADMIN_KEY` | empty | First tenant and admin key |
| `ERAG_BOOTSTRAP_ADMIN_GROUPS` | empty | Access groups for the bootstrap admin |
| `ERAG_TENANT_NAME` | `default` | Tenant name |

### Retrieval settings

| Variable | Default | Description |
| --- | --- | --- |
| `ERAG_EMBEDDING_PROVIDER` | `hashing` | `hashing`, `gemini`, or `local` |
| `ERAG_EMBEDDING_DIM` | `768` | Embedding dimension |
| `ERAG_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `ERAG_LOCAL_EMBEDDING_PATH` | empty | Sentence Transformers path or model ID |
| `ERAG_TOP_K` | `4` | Number of passages returned |
| `ERAG_CANDIDATE_K` | `20` | Hybrid candidate pool size |
| `ERAG_MMR_LAMBDA` | `0.75` | Relevance/diversity balance |
| `ERAG_MIN_SUPPORT` | `0.25` | Minimum evidence threshold |
| `ERAG_MAX_RETRIEVAL_LOOPS` | `1` | Corrective retrieval retries |
| `ERAG_QUERY_EXPANSION` | `false` | Search with paraphrases |

### Generation settings

| Variable | Default | Description |
| --- | --- | --- |
| `ERAG_LLM_ORDER` | `fake` | Comma-separated providers: `fake`, `gemini`, `local` |
| `ERAG_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini generation model |
| `GEMINI_API_KEY` | empty | Gemini API credential |
| `ERAG_LOCAL_LLM_URL` | empty | OpenAI-compatible local server URL |
| `ERAG_LOCAL_LLM_MODEL` | empty | Local model name |
| `ERAG_LLM_TIMEOUT_S` | `30` | Model request timeout |
| `ERAG_LLM_RETRIES` | `1` | Model retry count |

### Security and limits

| Variable | Default | Description |
| --- | --- | --- |
| `ERAG_REDACT_INGEST` | `true` | Redact secrets and PII while ingesting |
| `ERAG_REDACT_PII` | `true` | Redact PII in questions and traces |
| `ERAG_RATE_BURST` | `30` | Maximum burst per API key |
| `ERAG_RATE_PER_SEC` | `2` | Sustained request rate per second |
| `ERAG_DAILY_TOKEN_BUDGET` | `200000` | Per-key rolling 24-hour token budget |
| `ERAG_DAILY_COST_BUDGET_USD` | `2` | Per-key rolling 24-hour cost budget |
| `ERAG_MAX_QUESTION_CHARS` | `2000` | Maximum question length |
| `ERAG_CORS_ORIGINS` | empty | Comma-separated CORS origins |
| `ERAG_METRICS_TOKEN` | empty | Optional bearer token for `/metrics` |

See `src/agentic_enterprise_rag/config.py` for validation rules and the full settings list.

## Retrieval modes

| Mode | Description | Best for |
| --- | --- | --- |
| `vector` | Semantic similarity from embeddings | Natural-language and paraphrased questions |
| `bm25` | Keyword and term-frequency ranking | Exact names, codes, and error strings |
| `hybrid` | Combined vector and BM25 candidates with MMR | General-purpose document search |

If you change the embedding provider or dimensions, run `agentic_enterprise_rag reembed` because existing vectors must match the new model.

## Agent and multi-agent modes

The agent mode executes a bounded tool loop. Available tools include document search, document reading, and calculation.

```bash
agentic_enterprise_rag agent "What is 15% of 240?"
agentic_enterprise_rag agent "What is the default value of max_retries?"
```

The research mode separates work across roles:

```bash
agentic_enterprise_rag research \
  "How are retries configured and how do I authenticate requests?"
```

The supervisor divides the question, researchers gather evidence, an analyst synthesizes it, and a critic checks whether the final response is supported.

## Evaluation and quality gates

Run the offline quality gate:

```bash
agentic_enterprise_rag ci \
  --golden sample/golden.json \
  --docs sample/docs \
  --baseline eval/baseline.json
```

Options:

- `--live` uses the configured real models instead of deterministic offline providers.
- `--write-baseline` writes a new baseline.
- `--markdown gate-report.md` also writes a pull-request-ready report.

The CI workflow runs tests and this gate for pushes and pull requests.

## Observability

The API exposes:

- `/healthz` for process liveness
- `/readyz` for database readiness
- `/metrics` for Prometheus-format metrics
- `X-Request-ID` on HTTP responses
- Structured JSON logs when `ERAG_LOG_JSON=true`

Metrics can be protected with:

```dotenv
ERAG_METRICS_TOKEN=a-long-metrics-bearer-token
```

Optional integrations include Langfuse, LangSmith, and an EvalOps endpoint.

## Production deployment

### Supabase and Render

The repository includes `render.yaml` for a Render API and Streamlit UI.

1. Create a Supabase project.
2. Enable or run the pgvector migration:

   ```bash
   agentic_enterprise_rag migration
   ```

3. Copy the migration output to the Supabase SQL editor or apply `supabase/migrations/001_init.sql`.
4. Set `ERAG_DATABASE_URL` to your Supabase PostgreSQL pooler connection string.
5. Set `ERAG_BOOTSTRAP_ADMIN_KEY` to a strong unique value.
6. Add `GEMINI_API_KEY` if using Gemini.
7. Use the Render Blueprint with `render.yaml`.
8. Set `ERAG_API_URL` on the UI service to the public API URL.

For a real embedding provider, re-embed after switching provider or model:

```bash
ERAG_EMBEDDING_PROVIDER=gemini \
GEMINI_API_KEY=your-key \
agentic_enterprise_rag reembed
```

Run an external deployment smoke test:

```bash
ERAG_URL=https://your-api.example.com \
ERAG_ADMIN_KEY=rk_your_admin_key \
python scripts/smoke_deployed.py
```

### Docker without Compose

Build and run the API image directly:

```bash
docker build -t agentic-enterprise-rag .
docker run --rm -p 8000:8000 \
  -e ERAG_EMBEDDING_PROVIDER=hashing \
  -e ERAG_LLM_ORDER=fake \
  -e ERAG_BOOTSTRAP_ADMIN_KEY="rk_replace_me" \
  agentic-enterprise-rag
```

## Project structure

```text
src/agentic_enterprise_rag/
├── api.py                 FastAPI routes
├── cli.py                 Command-line commands
├── config.py              Environment settings
├── service.py             Main RAG application service
├── ingest/                Loading, chunking, and ingestion
├── retrieve.py            Vector, BM25, and hybrid retrieval
├── graph/                 Corrective RAG graph implementations
├── agents/                Tool agent and multi-agent research
├── store/                 SQLite and PostgreSQL stores
├── security/              Authentication, authorization, and guards
├── cache.py               Exact and semantic caching
├── evaluation/            Golden-set and quality-gate tooling
├── finetune/              Fine-tuning and embedder measurement
├── observability/         Logs, traces, and metrics
└── mcp_server.py          MCP integration

sample/                    Example documents and golden test cases
scripts/                   Remote ingestion and deployment smoke tests
supabase/                  PostgreSQL migration
ui/streamlit_app.py        Streamlit web application
tests/                     Automated test suite
```

## Testing

Install development dependencies and run the suite:

```bash
python -m pip install -e ".[dev]"
pytest
```

Run the evaluation gate:

```bash
agentic_enterprise_rag ci
```

Run both in the way used by CI:

```bash
pytest
agentic_enterprise_rag ci \
  --golden sample/golden.json \
  --docs sample/docs \
  --baseline eval/baseline.json \
  --markdown gate-report.md
```

## Troubleshooting

### The API says the database is not ready

Check `/readyz`, verify `ERAG_DATABASE_URL`, and confirm PostgreSQL or Supabase is reachable.

### A key is rejected

API keys must use the `Bearer` authorization scheme:

```text
Authorization: Bearer rk_your_key
```

The bootstrap key is only created from `ERAG_BOOTSTRAP_ADMIN_KEY` when the application starts. Confirm the environment variable and restart the API.

### Docker cannot start PostgreSQL

Check the password variable:

```bash
docker compose config
docker compose logs db
```

Do not use the literal example password for a public deployment.

### Answers are refused too often

Try a lower support threshold for retrieval:

```dotenv
ERAG_MIN_SUPPORT=0.15
```

Then re-run the evaluation gate. Lowering this threshold can increase the risk of unsupported answers.

### Answers are using the wrong model

Set provider order explicitly:

```dotenv
ERAG_LLM_ORDER=gemini,fake
GEMINI_API_KEY=your-key
```

### Documents do not appear

Confirm they have `.md` or `.txt` extensions, rerun ingestion, and verify the API key has access to the document's groups.

### I changed the embedding provider

Re-embed the complete corpus:

```bash
agentic_enterprise_rag reembed
```

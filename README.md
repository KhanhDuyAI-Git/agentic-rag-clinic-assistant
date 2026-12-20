# RAG Clinic — Vietnamese Dental Clinic Assistant

A Vietnamese-language dental clinic assistant built as a **tool-calling
agent** (not a plain RAG pipeline): a LangChain `ChatOpenAI` loop proposes
tool calls, deterministic code validates and executes them against a
SQLite backend and a Chroma vector store, and the model writes the final
answer. It handles service prices, appointment booking with a
pending→confirm safety flow, and policy/procedure questions over clinic
documents — with role-based permissions (customer vs receptionist),
Redis session memory, an SSE pipeline-trace UI, and a RAGAS evaluation
harness.

> All clinic data (patients, appointments, services, doctors) and the
> system prompts are **synthetic / Vietnamese** — this is a portfolio
> project, not a production system.

## Demo

![Live demo: a booking request streams the answer token-by-token while
the right panel shows each pipeline stage (LLM round → validate →
run_tool → ToolMessage) lighting up over SSE](docs/images/demo.webp)

[Watch the full-quality video](https://github.com/user-attachments/assets/012c3cc0-2264-4f57-988f-809bc258a053)

## Features

- **Tool-calling agent loop** — max 5 rounds (`MAX_TOOL_ROUNDS`), each
  proposal validated then executed; results fed back as `ToolMessage`s;
  bounded fallback to a plain-text answer when rounds run out.
- **9 permission-scoped tools** — service lookup/resolution, availability
  check, appointment booking/lookup/confirm/cancel/reschedule, and
  `vector_search` over clinic documents. Customers get 5 tools; the
  receptionist token unlocks all 9 plus a private document store.
- **Live SQL branch for transactional data** — prices, durations, doctor
  schedules, and bookings always come from SQLite, never from embeddings.
- **Document branch for policies/procedures** — `vector_search` runs
  LLM-generated query variants through BM25 + Chroma vector search,
  fused with Reciprocal Rank Fusion and reranked by Cohere
  (`rerank-multilingual-v3.0`).
- **Layered defenses** — permission card → JSON-Schema argument
  validation → ID-provenance guard (IDs must come from tool results or
  the user, never invented) → per-tool business rules → bookings stay
  `pending` until a receptionist confirms.
- **Session memory** — Redis-backed, last 10 messages, 2 h TTL,
  degrades gracefully to stateless when Redis is down.
- **Trace UI** — `GET /chat` renders the pipeline live over SSE
  (`POST /ask/stream`): permission card, each LLM round, validation,
  tool execution, and `ToolMessage` results light up node by node.
- **PDF ingestion pipeline** — page classification (digital/scan/form),
  OCR for scanned pages, quality gates, and PII tokenization
  (Presidio + reversible mapping) for private documents.
- **RAGAS evaluation** — golden QA dataset + 6-metric scoring harness
  (see [Evaluation](#evaluation)).

## Architecture

```
Browser ── /chat (static UI) ── POST /ask/stream (SSE)
                                  │
API (FastAPI)                     ▼
   ├─ X-Token header → PermissionCard (customer | receptionist)
   │     customer:     5 tools, user_store only
   │     receptionist: 9 tools, user_store + receptionist_store
   ├─ get_session_history(session_id)  ← Redis (10 msgs, 2h TTL)
   └─ run_turn(question, history, card)
         SystemMessage(role prompt) + history + HumanMessage
         LOOP (max 5 rounds):
           LLM proposes tool_calls
             → validate_proposal_tool   (name + JSON-Schema args)
             → validate_id_provenance   (IDs must exist in context)
             → execute tool:
                 ├─ SQLite tools → data/public/sql/clinic.db
                 └─ vector_search → Chroma (BM25 + vector → RRF → Cohere rerank)
             → ToolMessage appended (result or error)
         → final AIMessage = answer + citations
```

**Design decisions (from the code):**

- **SQL for prices/availability, vectors for prose.** Service prices and
  schedules are live transactional data — embeddings would serve stale
  numbers. `lookup_service` even resolves names through the vector index
  but joins back to SQLite for the authoritative price/duration.
- **bge-m3 via Ollama** for embeddings: multilingual model chosen for
  Vietnamese text, run locally to keep ingestion cheap.
- **Fusion + rerank**: BM25 covers exact terms (service codes, policies),
  vector search covers paraphrases; RRF merges ranks without score
  calibration, and the Cohere cross-encoder keeps only the top
  `RERANK_TOP_N` chunks for the prompt — a cost/precision trade-off.
- **ID provenance guard**: the model may copy IDs (`DV_*`, `APT-*`,
  `PAT-*`) from tool results or user text but must never invent them —
  violations are fed back as errors so the model can look the real ID up.
- **Pending-then-confirm writes**: every booking inserts
  `status='pending'`; confirmation is a separate receptionist-only tool
  call, so a hallucinated or premature "confirmed" cannot happen.
- **PII is opt-in by source**: only the `private` ingest source runs the
  Presidio detection → validation → context → policy → reversible-token
  pipeline; public/internal documents skip it.

## Screenshots

Placeholder — capture these once the app is running:

| File | What to capture |
|------|-----------------|
| `docs/images/chat.png` | `/chat` with a policy question: answer + citations/tools panel |
| `docs/images/trace-mid.png` | Pipeline mid-flight: `LLM Router` node pulsing while the agent waits on the model |
| `docs/images/trace-booking.png` | Full booking trace after completion: `resolve_service` → `check_availability` → `book_appointment` → `ToolMessage` nodes all green |
| `docs/images/receptionist.png` | Same UI in receptionist mode showing the extra tools |

## Quickstart

### Prerequisites

- Python 3.11+, Redis, and **Ollama** running locally with `bge-m3`
  pulled (`ollama pull bge-m3`)
- An OpenAI API key (agent LLM, default `gpt-4o`)
- A Cohere API key — required for the reranker used by `vector_search`
  and eval (document questions will fail without it)
- Optional: `LLAMA_CLOUD_API_KEY` only if you want the paid
  LlamaParse fallback tier in PDF ingestion

### Setup

```bash
# Windows
git clone <repo-url> && cd rag-clinic
py -3.11 -m venv venv
venv\Scripts\activate

# macOS / Linux
python3.11 -m venv venv
source venv/bin/activate
```

```bash
pip install -r requirements.txt
pip install -e .            # editable install → `api`, `router`, ... importable
copy .env.example .env      # Windows — then fill in real values
# cp .env.example .env      # macOS/Linux
```

`.env` minimum: `OPENAI_API_KEY`, `OLLAMA_BASE_URL`, `EMBEDDINGS_MODEL`,
`LLM_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `TEMPERATURE`,
`REDIS_URL`, `RECEPTIONIST_TOKEN`. See the table below.

### Database + indexes (one-time)

The SQLite DB and Chroma store are **gitignored** — build them locally:

```bash
# SQLite schema + synthetic seed data (order matters: services first)
python data/public/sql/init_services.py
python data/public/sql/init_doctors.py
python data/public/sql/init_appointments.py

# Service-catalog vector index (used by lookup_service recall mode)
set PYTHONPATH=src            # Windows — not needed after `pip install -e .`
python scripts/build_service_index.py
```

Full document ingestion (clinic policies → Chroma `user_store` /
`receptionist_store`) additionally needs source PDFs under
`data/public/exports/` (not in the repo) and runs via
`python src/ingestion/dispatcher_pdf.py --source public`.

### Run

```bash
uvicorn api.app:app --reload     # API + UI → http://localhost:8000/chat
python src/router/turn.py        # optional: terminal REPL chat
```

### Docker (app + Redis only)

Ollama stays a **host** dependency — point the container at it:

```bash
docker compose up --build
# .env must set:  OLLAMA_BASE_URL=http://host.docker.internal:11434
# and mount or pre-build data/public/sql/clinic.db + chroma_db/
```

See `docker-compose.yml` for the volume/env wiring.

## Environment variables

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `OPENAI_API_KEY` | yes | — | Agent LLM + RAGAS judge |
| `OLLAMA_BASE_URL` | yes | — | Ollama endpoint for embeddings |
| `EMBEDDINGS_MODEL` | yes | — | e.g. `bge-m3` |
| `LLM_MODEL` | yes | — | e.g. `gpt-4o` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | yes* | — | *read by config but currently unused — chunker hardcodes 400/50 |
| `TOP_K` | no | `5` | service-catalog recall in `lookup_service` |
| `RETRIEVE_K` | no | `12` | BM25/vector candidate pool before fusion |
| `RERANK_TOP_N` | no | `5` | chunks kept after Cohere rerank |
| `TEMPERATURE` | yes | — | LLM sampling temperature |
| `REDIS_URL` | yes | — | session memory (e.g. `redis://localhost:6379/0`) |
| `RECEPTIONIST_TOKEN` | yes | — | shared secret enabling the receptionist card |
| `CHROMA_PERSIST_DIR` | no | `chroma_db` | Chroma persistence dir |
| `MEDIUM_LLM_MODEL` | eval only | — | cheaper model for golden-set generation |
| `COHERE_API_KEY` | for docs/eval | — | reranker + eval embeddings path |
| `LLAMA_CLOUD_API_KEY` | optional | — | paid PDF-parse fallback tier |

## Evaluation

```bash
# 1) generate golden QA pairs from ingested chunks (needs MEDIUM_LLM_MODEL)
python src/eval/generate_qa.py

# 2) run retrieval + RAGAS scoring → src/golden_dataset/ragas_evaluation_report.csv
python src/golden_dataset/run_eval.py

# 3) ablation: paired before/after rerank on the same golden set
#    (predictions are resume-safe; scoring checkpoints per metric)
RAGAS_DO_NOT_TRACK=true PYTHONPATH=src python -u src/golden_dataset/run_ablation.py
# or score-only if predictions already exist:
RAGAS_DO_NOT_TRACK=true PYTHONPATH=src python -u src/golden_dataset/score_ablation.py
```

Ablation run (2026-12-18, judge `gpt-4o-mini`, n=120 questions, corpus of
110 embedded chunks; `norank` = BM25+vector hybrid only, `rerank` = hybrid +
Cohere `rerank-multilingual-v3.0`; answers generated by `gpt-4o`):

| Metric | No rerank | + Rerank | Δ |
|--------|-----------|----------|---|
| Context precision | 0.767 | 0.921 | **+0.154** |
| Context recall | 0.992 | 0.983 | −0.008 |
| Context relevance | 0.931 | 0.929 | −0.002 |
| Faithfulness | 0.949 | 0.955 | +0.006 |
| Answer relevancy | 0.818 | 0.826 | +0.008 |
| Answer correctness | 0.788 | 0.827 | **+0.038** |

Per-question (rerank − norank): context precision improved on 72/120
questions vs 15 worsened; recall and relevance were already saturated by the
hybrid stage, so rerank's measured value is precision, not coverage.

The golden datasets (`clinic_qa.jsonl`, `clinic_RAG.jsonl`, ablation files,
report CSVs) are gitignored — they are regenerated locally, not shipped.

## Local latency benchmark

I benchmarked four representative customer tasks locally with the demo configuration (`gpt-4o`, `bge-m3` embeddings through Ollama, Redis session memory enabled). Each task used ten scenarios repeated three times, for 30 sequential requests per task and 120 requests in total. Every request used a fresh session. Pilot and warm-up requests were excluded.

| Task | Success | p50 | p90 | p95 |
|---|---:|---:|---:|---:|
| Policy question (`vector_search`) | 27/30 | 9.698s | 11.065s | 11.772s |
| Service-price lookup (`lookup_service`) | 30/30 | 5.961s | 6.652s | 6.887s |
| Availability check (`check_availability`) | 30/30 | 6.731s | 7.495s | 8.135s |
| Appointment booking (`book_appointment`) | 30/30 | 8.144s | 9.872s | 10.399s |
| **All tasks** | **117/120** | **7.469s** | **10.305s** | **10.890s** |

Success was verified against task-specific outcomes: citations for policy answers, exact prices for price lookup, valid free slots for availability checks, and exactly one matching `pending` appointment in SQLite for booking requests. Latency percentiles include successful requests only. The three failures were repetitions of one doctor-specialty question where the model answered without calling `vector_search` and reported missing information. Investigation showed that the relevant chunk was present and ranked first when `vector_search` was called directly; the routing prompt did not explicitly cover doctors and their specialties. After expanding that prompt scope, the failed question passed three of three regression checks with citations, while chitchat still skipped tools and price lookup still used `lookup_service`. The original benchmark numbers above were not rewritten.

Stage-level traces showed that retrieval, service resolution and LLM rounds dominate latency. Service resolution through recall/embedding took roughly 2.7–3.0s, while availability calculation and booking writes in SQLite took about 9ms and 21ms respectively. Booking was slower than price lookup mainly because it required three to four LLM rounds instead of two.

This is a local, single-user benchmark, not a production SLA or a concurrency test. The next optimization targets are reducing LLM rounds and avoiding recall/embedding when a service name matches exactly or a trusted service ID is already available.

## Tests

```bash
# Offline unit tests (no network/LLM/Redis/Ollama needed)
pytest

# Live end-to-end checks (need server + full env running)
python scripts/test_api_fullflow.py     # 9-case API checklist
python scripts/test_chat_scenarios.py   # multi-turn customer scenarios
python scripts/test_id_guard.py         # ID-hallucination stress suite
```

CI (`.github/workflows/ci.yml`) runs only the offline `pytest` suite.

## Project layout

```
src/
  api/            FastAPI app, permission card, schemas, chat UI (static/)
  router/         agent loop, system prompts, tool schemas, validators
  tools/          9 tool functions (SQLite + Chroma backed)
  session_memory/ Redis chat history (10 msgs, 2h TTL)
  pipeline/       hybrid retriever (BM25+vector→RRF), Cohere reranker
  ingestion/      PDF ingest pipeline (parse→classify→OCR→PII→chunks)
  eval/           golden-dataset QA generation
  golden_dataset/ RAGAS eval runner + rerank-ablation harness (datasets are local-only)
scripts/          index builder + live e2e test scripts
data/public/sql/  SQLite schema + synthetic seed scripts (clinic.db local-only)
```

## Known limitations

- **Dead/unused code present**: `pipeline/service.py` + `pipeline/cache.py`
  (an answer-cache layer that is not wired into the API — `cached` in the
  response is always `false`), `retriever.generate_hyde_doc` /
  `decompose_query`, `ingestion/loader.py`, `ingestion/build_store.py`
  (broken import), and the table→SQL-catalog routing modules
  (`table_routing.py`, `table_route_exec.py`) which are not called by the
  live ingest path.
- `CHUNK_SIZE`/`CHUNK_OVERLAP` env vars are read but unused (chunker
  hardcodes 400/50).
- Eval is a **single run** (n=120 questions over a corpus of only 110
  embedded chunks, locally generated data) — directional, not a
  benchmark.
- `clinic.db` and `chroma_db/` are gitignored; a fresh clone needs the
  init + index steps above before doc questions work.
- No authentication beyond the shared receptionist token; no rate
  limiting; single-worker assumptions in the booking race guard.

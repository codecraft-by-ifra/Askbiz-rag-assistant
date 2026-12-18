# AskBiz — Agentic PostgreSQL + Hybrid RAG E-Commerce Assistant

An end-to-end **agentic RAG** portfolio project in Python 3.11+ for a fictional e-commerce store (**AskBiz**). A tool-calling Gemini agent autonomously decides whether to query PostgreSQL (`sql_query`), search store policy markdown documents (`search_documents`), or combine both in a single turn with live Server-Sent Events (SSE) streaming and full source attribution.

---

## Demo

> **[Demo GIF Placeholder — 60–90s Walkthrough]**  
> Replace this placeholder with your recorded screen capture (e.g., `![AskBiz Demo](docs/assets/demo.gif)`) showing live SSE tool calls, streamed tokens, SQL dataframe output, retrieved policy chunks, and `"How I got this answer"` inspection.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit Chat UI (frontend/app.py)"] -->|"POST /chat (SSE stream)"| API["FastAPI Backend (app/main.py)"]
    API -->|"asyncio.to_thread + Queue"| Agent["Agent Loop (max_steps=5, sql_retry=1)"]
    Agent -->|"tool definitions + retry/backoff"| LLM["LLMProvider (GeminiLLMProvider)"]
    Agent -->|"sql_query(sql)"| Validator["sqlglot AST Validator (Postgres dialect)"]
    Validator -->|"LIMIT <= 50, 6-table allow-list"| RO["askbiz_readonly Role (5s timeout, read-only)"]
    RO -->|"SELECT business tables"| PG[("PostgreSQL 16 + pgvector")]
    Agent -->|"search_documents(query)"| Hybrid["Hybrid Retriever (GIN FTS + HNSW Cosine + RRF k=60)"]
    Hybrid -->|"Optional top 10 -> top 5"| Reranker["GeminiReranker (RRF fallback)"]
    Hybrid -->|"SELECT document_chunks"| PG
    Agent -->|"Structured JSON + optional Langfuse"| Tracer["Tracer Interface"]
```

### Core Capabilities
- **Autonomous Tool Routing:** Routes quantitative questions to PostgreSQL, policy questions to hybrid RAG, and mixed questions (such as delayed order `#1042` compensation) to both tools in one turn.
- **Defense-in-Depth SQL Safety:** Parses every generated query via `sqlglot` AST (`dialect="postgres"`), enforces a strict 6-table / column allow-list, blocks dangerous functions (`pg_sleep`, `pg_read_file`, `dblink`, `set_config`), caps `LIMIT 50`, and executes through a database role (`askbiz_readonly`) with `default_transaction_read_only = on`, `statement_timeout = '5000ms'`, and **zero `SELECT` access** to `document_chunks`.
- **Hybrid RAG + Optional Reranker:** Combines PostgreSQL `ts_rank_cd` full-text search (GIN `tsvector`) with `pgvector` cosine similarity (HNSW `vector(768)`), merges with Reciprocal Rank Fusion (`k = 60`), and optionally reranks top 10 candidates down to 5 in one Gemini JSON call (`RAG_USE_RERANKER=true`) with automatic RRF fallback.
- **Live SSE Streaming & Traceability:** Streams `tool_call`, `token`, `sources`, `done`, and sanitized `error` events to Streamlit's `"How I got this answer"` panel.

---

## Quick Start (One-Command Docker Setup)

### Prerequisites
- Docker & Docker Compose
- Free-tier Google AI Studio API key (`GEMINI_API_KEY`)

### 1. Configure Environment
```bash
cp .env.example .env
# PowerShell: Copy-Item .env.example .env
```
Edit `.env` and set your `GEMINI_API_KEY`.

### 2. Start PostgreSQL (`pgvector`), FastAPI, and Streamlit
```bash
docker compose up --build -d
```

### 3. Seed Synthetic Data & Ingest Policy Documents
```bash
# Seed 150 customers, 8 categories, 60 products, 1,000 orders (#1000-#1999), ~2,500 items, 1,000 payments
docker compose exec app python -m scripts.seed_db

# Chunk, embed, and idempotently store the 5 policy markdown files
docker compose exec app python -m scripts.ingest_docs
```

### 4. Open the App
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

---

## Local Development & Tests (Without Running App Containers)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Start only Postgres for local scripts/evals
docker compose up -d postgres
python -m scripts.seed_db
python -m scripts.ingest_docs

# Run offline unit & contract tests (zero Gemini quota used)
pytest -v

# Run backend & frontend locally
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
streamlit run frontend/app.py --server.port 8501
```

*(Optional Langfuse observability: install `pip install -e ".[observability]"` and set `LANGFUSE_ENABLED=true` plus `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env`.)*

---

## Example Conversations

### 1. SQL Analytics Query
> **User:** *What are the top 5 product categories by total revenue?*  
> **Tool Used:** `sql_query`  
> **Behavior:** Agent generates a `JOIN` across `order_items -> products -> categories`, `sqlglot` validates tables/columns and enforces `LIMIT 5`, `askbiz_readonly` executes it, and `"How I got this answer"` renders the SQL + Pandas dataframe.

### 2. Policy Document Query
> **User:** *What is the return window and restocking fee for opened electronics?*  
> **Tool Used:** `search_documents`  
> **Behavior:** Hybrid search surfaces `return_policy.md`, and the assistant cites the **30-day** return window (**45 days** for AskBiz Plus), **$7.99** change-of-mind return shipping fee, and **15%** restocking fee on opened `Electronics` without a defect.

### 3. Mixed SQL + Policy Query (Order `#1042`)
> **User:** *What is the status of order #1042, and am I eligible for a shipping refund?*  
> **Tools Used:** `sql_query` + `search_documents` (parallel dual-tool call)  
> **Behavior:** `sql_query` confirms Order `#1042` (`$629.98`) is `delayed` on `express` shipping and past its `promised_delivery_date` by ~7 days; `search_documents` retrieves `shipping_policy.md` Section 4, explaining eligibility for a **100% shipping fee refund** plus either a **100% cancellation refund** or **15% courtesy store credit (capped at $50.00)**.

### 4. Strict Abstention (Out-of-Scope Policy)
> **User:** *What is AskBiz's policy on retail franchise licensing fees and partner commission rates?*  
> **Tool Used:** `search_documents`  
> **Behavior:** Retrieved chunks do not contain franchise rules, so the agent outputs the exact abstention phrase:  
> `"I couldn't find this in the policy documents"`

---

## Key Design Decisions

1. **Why `pgvector` Inside PostgreSQL Instead of a Separate Vector Database?**
   - Keeping relational business data and document embeddings inside a single PostgreSQL 16 instance avoids cross-database sync bugs, gives ACID transactional upserts per `source_file`, and lets us combine GIN full-text search and HNSW cosine similarity in one infrastructure service.
   - Using Matryoshka truncation (`EMBEDDING_DIM=768` on `gemini-embedding-001`) fits comfortably under `pgvector`'s 2,000-dimension HNSW index ceiling while reducing vector storage 4× compared to 3,072 dimensions.

2. **Why Both `sqlglot` AST Validation and a Read-Only Database Role (`askbiz_readonly`)?**
   - Prompt instructions alone cannot prevent SQL injection or hallucinated tables, and regex filters break on nested CTEs or comments. `sqlglot` inspects the actual PostgreSQL AST (`SELECT`/`WITH ... SELECT` only, scope-aware table/column allow-list, blocked system functions, enforced `LIMIT 50`).
   - Even if an unforeseen parser edge case ever passed, `askbiz_readonly` enforces defense-in-depth at the database layer (`default_transaction_read_only = on`, `statement_timeout = 5000ms`, zero `SELECT` privileges on `document_chunks`).

3. **Why Hybrid Search (FTS + Vector) + Reciprocal Rank Fusion (`k = 60`)?**
   - Pure full-text search (`plainto_tsquery`) misses paraphrased user questions, while pure dense embeddings can rank exact policy numbers, SKUs, or program names (`AskBiz Care+`, `AES-256`, `$75.00`) lower than conceptually similar text. RRF merges ranks cleanly (`1 / (60 + rank)`) without requiring score normalization between `ts_rank_cd` and cosine similarity.

4. **Why an Optional Single-Call Gemini LLM Reranker (`RAG_USE_RERANKER=false`)?**
   - Sending top 10 RRF candidates in one JSON call (`response_schema=list[int]`) avoids heavy local cross-encoder GPU/RAM dependencies and minimizes free-tier RPM consumption. Wrapping it behind an abstract `Reranker` interface with automatic fallback to RRF order on any failure keeps the retrieval path resilient and easily swappable to `bge-reranker` later.

---

## Evaluation Results

Run the 25-question benchmark (`10 SQL`, `10 Document`, `5 Mixed`) and 4-mode retrieval ablation:
```bash
python -m evals.run_eval --delay-seconds 4.0
```
*(Or `--retrieval-only` for a fast retrieval ablation, `--limit 6` for a balanced smoke test, and `--judge` to enable Gemini LLM-as-judge on mixed questions.)*

### Routing Accuracy

| Category | Passed | Total | Accuracy |
|---|---:|---:|---:|
| sql | 10 | 10 | 100.0% |
| document | 10 | 10 | 100.0% |
| mixed | 5 | 5 | 100.0% |
| overall | 25 | 25 | 100.0% |

### Answer Correctness (Deterministic)

| Category | Passed | Total | Accuracy |
|---|---:|---:|---:|
| sql | 9 | 10 | 90.0% |
| document | 10 | 10 | 100.0% |
| mixed | 5 | 5 | 100.0% |
| overall | 24 | 25 | 96.0% |

*(In `sql_10`, the agent routed correctly and generated valid SQL, but filtered out `cancelled` orders while `expected_sql` summed across all order statuses.)*

### Retrieval Hit Rate @5 Ablation

| Method | Hits @5 | Queries | Hit Rate @5 | MRR @5 |
|---|---:|---:|---:|---:|
| FTS-only | 0 | 14 | 0.0% | 0.0000 |
| Vector-only | 14 | 14 | 100.0% | 1.0000 |
| Hybrid (RRF) | 14 | 14 | 100.0% | 1.0000 |
| Hybrid + Gemini Reranker | 14 | 14 | 100.0% | 1.0000 |

---

## Failure Modes Found & Fixed

1. **Invalid / Unsafe LLM-Generated SQL & Hallucinated Columns:**
   - *Fix:* Built a scope-aware `sqlglot` AST validator (`traverse_scope`) plus `SQL_RETRY_LIMIT=1` self-correction using sanitized PostgreSQL errors, and disabled `sql_query` on subsequent turns once retries are exhausted.
2. **Infinite Agent Tool Loops:**
   - *Fix:* Enforced a hard `AGENT_MAX_STEPS=5` ceiling returning a graceful fallback message (`max_steps_reached=True`).
3. **Policy Hallucination When Docs Lack Answers:**
   - *Fix:* Added explicit system-prompt grounding and a strict verbatim abstention phrase (`"I couldn't find this in the policy documents"`), tested via `doc_10` in `evals/questions.json`.
4. **Malformed Tool Arguments & Multi-Turn Thinking Signatures:**
   - *Fix:* `ToolRegistry.dispatch()` validates argument types before invoking handlers and returns structured error dicts instead of crashing; `Message.provider_payload` preserves opaque Gemini `Content` parts across tool turns while filtering internal thinking text from user responses.
5. **Embedding Dimension Exceeding `pgvector` HNSW Limit (`3072 > 2000`):**
   - *Fix:* Configured `gemini-embedding-001` with MRL `output_dimensionality=768` + L2 normalization so vectors index cleanly under `pgvector` HNSW (`<= 2000` dims).

---

## Limitations & What I Would Improve Next

- **Free-Tier Quota Sensitivity:** Gemini API free-tier RPM/RPD caps require `--delay-seconds` pacing on full 25-question evaluations and keeping `RAG_USE_RERANKER=false` by default.
- **Ephemeral Client-Side Chat History:** Conversations live in Streamlit `st.session_state`; persisting threads in PostgreSQL would enable multi-session auditability and user feedback collection (`thumbs up/down`).
- **Local Cross-Encoder Option:** Adding a lightweight ONNX/SentenceTransformers `CrossEncoderReranker` implementation behind `app/rag/reranker.py` would eliminate LLM latency and quota cost for reranking.
- **Semantic Layer / SQL Views:** Defining curated PostgreSQL views (e.g., `order_fulfillment_summary`) alongside raw tables would simplify multi-join revenue/margin questions for smaller models.
- **Automated Integration CI:** Adding a GitHub Actions workflow spinning up a `pgvector/pgvector:pg16` service container to run `pytest` plus live `seed_db` + `sql_tool` permission checks on every push.

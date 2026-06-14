# Darwinbox Agentic HCM Workflow Engine

Production-minded AI assignment MVP for expandable HR operations. The point of the system is not to be a chatbot demo; it is to show a small but real agent harness with bounded orchestration, grounded RAG, persisted HITL resume, observability, and reproducible Docker startup.

## What It Demonstrates

- Generic HR Operations Orchestrator with operation packs for leave, payroll, onboarding, and policy lookup.
- Bounded loop engineering: classify intent, load an operation pack, fill slots, retrieve policy, call a tool, verify, and either answer or escalate.
- Uploadable HR policy RAG for PDF, DOCX, TXT, and Markdown with metadata, hybrid retrieval, and local BGE-small embeddings.
- Persisted HITL resume flow with approve, reject, edit, and resume.
- Langfuse observability when keys are configured, plus local JSON trace fallback.
- LiteLLM routing with OpenRouter and Groq as optional model providers.
- Mem0 scoped only to explicit non-sensitive user preferences.
- Docker-first startup with FastAPI, Streamlit, Postgres + pgvector, and optional n8n as an edge automation layer.

## Quick Start

```bash
cp .env.example .env.local
docker compose up --build
```

Open:

- Streamlit cockpit: http://localhost:8501
- FastAPI docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

If you previously ran an older version of the app, reset the local database once because the vector dimension changed from 1536 to 384:

```bash
docker compose down -v
docker compose up --build
```

## Environment

Add provider keys to `.env.local` when available:

```env
OPENROUTER_API_KEY=...
GROQ_API_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
MEM0_API_KEY=...
```

The app still runs without provider keys using deterministic fallbacks. Local embeddings always use `BAAI/bge-small-en-v1.5` through FastEmbed/ONNX.

## Architecture

```text
                        +-------------------+
                        |  Streamlit Cockpit |
                        |  chat, upload, HITL|
                        +---------+---------+
                                  |
                                  v
                        +-------------------+
                        |      FastAPI      |
                        | /chat /upload /   |
                        | reviews / ops /   |
                        | traces / health   |
                        +---------+---------+
                                  |
                                  v
                 +------------------------------------+
                 |        HCMHarness Loop             |
                 | classify -> pack -> slots -> RAG   |
                 | -> tool -> verify -> answer/HITL   |
                 +----------+-----------+-------------+
                            |           |
                            |           +-------------------+
                            |                               |
                            v                               v
             +---------------------------+    +---------------------------+
             | Operation Registry       |    |  Policy / RAG Retriever   |
             | packs, slots, tools,     |    | pgvector HNSW + full-text |
             | risk, eval cases         |    | metadata filtering        |
             +-------------+-------------+    +------------+--------------+
                           |                               |
                           v                               v
              +---------------------------+    +---------------------------+
              | Typed Tool Adapters       |    | Postgres State & Evidence |
              | leave, payroll, onboard   |    | sessions, traces, docs,   |
              | and policy lookups        |    | chunks, human reviews     |
              +-------------+-------------+    +-------------+-------------+
                            |                               |
                            v                               v
             +---------------------------+     +--------------------------+
             | Verifier, retry, cost     |     | Langfuse / local traces  |
             | guard, HITL escalation    |     | eval scores, audit trail |
             +---------------------------+     +--------------------------+
```

## Key Design Decisions

- Keep one reusable orchestrator instead of separate hardcoded flows per HR use case.
- Treat new HR operations as operation packs: intent examples, required slots, allowed tools, policy namespaces, risk level, and eval cases.
- Keep the loop bounded and observable. The agent does not reason forever.
- Use hybrid retrieval rather than vector-only search so policy answers stay grounded and auditable.
- Store only durable, non-sensitive preference memory in Mem0. Session state and HITL state stay in Postgres.
- Make Docker the normal startup path so reviewers can run the whole stack without local dependency surprises.
- Prefer production-shaped boundaries over microservices. The MVP stays small enough to explain in an interview.

## Manual Demo Flow

1. Upload `manual_test_docs/final_submission_hr_policy.md` in **Knowledge Upload**.
2. Ask: `According to the uploaded policy, how many remote work days can an employee request per week and when are they eligible?`
3. Ask: `What reimbursement is available if an employee loses home internet during an approved remote work day?`
4. Trigger a leave request.
5. Trigger a payroll request and show the clarifying month step.
6. Open **Human Review**, edit a payload, and resume it.
7. Open **Evaluations** and show the offline gates and Langfuse export note.

## Useful Commands

```bash
python -m pytest -q
python scripts/run_evals.py
python scripts/smoke_test.py
python scripts/cost_report.py
promptfoo eval -c promptfooconfig.yaml
docker compose config --quiet
docker compose build api ui
docker compose up -d
```

On Windows, if native Promptfoo runs are awkward, use Docker:

```bash
docker run --rm --add-host=host.docker.internal:host-gateway -v ${PWD}:/work -w /work node:20-bookworm bash -lc "npm install -g promptfoo@0.121.15 >/tmp/promptfoo-install.log 2>&1 && promptfoo eval -c promptfooconfig.docker.yaml --no-progress-bar"
```

## RAG Notes

- Chunk target: about 420 tokens with 70-token overlap.
- Metadata preserved: document id, filename, namespace, section, page, chunk index, tags, uploader, and timestamp.
- Retrieval: metadata filter first, then hybrid pgvector semantic ranking plus Postgres full-text rank.
- Embeddings: local `BAAI/bge-small-en-v1.5` with 384-dimensional vectors.
- Vector index: pgvector HNSW over `vector(384)` for ANN search.

## Evaluation Stack

- `python -m pytest -q` covers deterministic regression behavior.
- `python scripts/run_evals.py` runs the offline assignment eval suite.
- `promptfoo eval -c promptfooconfig.yaml` covers prompt injection, grounding, tool misuse, and safety.
- Langfuse exports scores when keys are configured; otherwise the app falls back to local traces and prints that state in eval output.

## Interview Summary

> I designed this as a small agent infrastructure harness, not a chatbot script. New HR operations plug in as operation packs with tool contracts, policy namespaces, risk levels, and eval cases. The agent runs a bounded, observable loop with retries, verification, cost limits, required evidence, persisted human escalation, and regression evals. The MVP is small enough to maintain, but the boundaries are production-shaped.

See also:

- [docs/architecture.md](docs/architecture.md)
- [docs/evals.md](docs/evals.md)
- [docs/cost_report.md](docs/cost_report.md)

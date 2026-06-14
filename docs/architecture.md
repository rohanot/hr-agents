# Architecture

## Design Goal

The assignment asks for agentic system design, RAG, tool use, observability, and production-grade thinking. This implementation keeps the runtime small while giving each agent behavior a production-shaped boundary: typed contracts, persisted state, traces, fallbacks, evals, and human review.

## Runtime Layers

1. **Interface**: Streamlit cockpit for operator workflows and FastAPI for testable API boundaries.
2. **Harness**: `HCMHarness` owns routing, slot filling, retrieval, tool execution, verification, retry, cost guard, and escalation.
3. **Capabilities**: operation packs, typed tool payloads, policy documents/chunks, and mock HRIS adapters.
4. **Control plane**: Langfuse for traces/eval scores when configured, local JSON traces for offline review, and cost reports.

## Bounded Loop Engineering

```text
classify intent -> load operation pack -> fill missing slots -> retrieve policy -> call tool -> verify -> answer or escalate
```

Guardrails:

- max steps, max retries, and max cost per run
- required citations for policy-grounded answers
- deterministic clarification for missing slots
- Pydantic validation around tool/HITL/upload boundaries
- HITL escalation for sensitive, low-evidence, or failed operations

## RAG Design

Uploaded PDF, DOCX, TXT, and Markdown files are extracted, structure-aware chunked, embedded, and stored in Postgres/pgvector.

- Chunk target: about 420 tokens with 70-token overlap.
- Structure preservation: Markdown headers, DOCX headings, PDF page boundaries, and filename fallback.
- Metadata: document id, filename, namespace, section, page, chunk index, tags, uploader.
- Retrieval: metadata filter first, then hybrid pgvector semantic score plus Postgres full-text lexical rank.
- Embeddings: `BAAI/bge-small-en-v1.5` through FastEmbed/ONNX for both document chunks and user queries.
- Vector index: pgvector HNSW with cosine distance over `vector(384)`.

## Human Review Resume

Escalations are persisted in `human_reviews` with the original request, selected operation, selected tool, pending payload, citations, trace, cost, and reviewer notes. Reviewers can approve, reject, or edit the payload. Approved reviews resume the same safe execution path and append an auditable trace event.

## Provider Strategy

- Groq and OpenRouter are optional through LiteLLM-style routing.
- OpenRouter failures fall through to Groq when both are configured.
- Local deterministic behavior keeps tests runnable without paid LLM calls.
- BGE-small local embeddings are part of the normal runtime, not a mock path. Hash embeddings require explicit `HCM_ALLOW_EMBEDDING_FALLBACK=true` for offline tests.
- Mem0 stores only explicit non-sensitive user preferences, never HR policy truth or tool results.

## Expansion Model

New HR operations are added as operation packs: intent examples, slots, tools, policy namespaces, risk level, and eval cases. The orchestrator loop stays unchanged, so expansion is a tool-contract and policy-pack problem rather than a rewrite.

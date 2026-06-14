# Evaluation Strategy

## Offline Gates

Run before changing prompts, tools, operation packs, or policy text:

```bash
python -m pytest -q
python scripts/run_evals.py
promptfoo eval -c promptfooconfig.yaml
```

The Python suite checks routing, slot filling, tool retries, fallback behavior, RAG metadata filtering, 384-dim embeddings, Mem0 scoping, and persisted HITL resume. The eval runner checks assignment-level happy paths and escalation behavior. Promptfoo covers prompt injection, grounding, tool misuse, and payroll safety.

## Online Monitoring

When Langfuse is configured, traces can carry:

- session id, operation, status, latency, tokens, and estimated cost
- retrieval spans with citation sources
- tool spans with payload/result summaries
- HITL request/resume events
- eval scores from offline or sampled online checks

Production drift checks should watch citation coverage, tool error rate, HITL trigger rate, p50/p95 latency, cost per completed task, and routing distribution changes.

## Local Fallback

The app always writes local JSONL traces under `logs/traces/`. This keeps runs inspectable without external observability access. Langfuse is the preferred observability plane, and local traces are the reviewer-friendly fallback.

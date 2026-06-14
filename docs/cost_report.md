# Cost Optimization Report

Generate current numbers:

```bash
python scripts/cost_report.py
```

The cost strategy is intentionally simple:

- deterministic slot extraction before model calls
- cheap routing/verifier model for routine decisions
- policy retrieval only for operations that declare policy namespaces
- bounded loop with max cost
- human review instead of repeated expensive retries
- provider routing through LiteLLM-compatible model names

The script compares this against a naive all-LLM baseline and requires at least 20% estimated reduction.


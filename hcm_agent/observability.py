from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any

from hcm_agent.models import TraceStep


class ObservabilityClient:
    def __init__(self):
        self.enabled = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
        self._client = None
        self.score_exports = 0
        self.score_export_errors = 0
        self.trace_exports = 0
        self.trace_export_errors = 0
        if self.enabled:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
                    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
                    host=os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or None,
                )
            except Exception:
                self.enabled = False
                self._client = None

    @property
    def mode(self) -> str:
        return "langfuse_active" if self.enabled and self._client else "local_trace_fallback_active"

    def emit_trace(
        self,
        *,
        session_id: str,
        name: str,
        input_summary: str,
        output_summary: str,
        steps: list[TraceStep],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled or not self._client:
            return
        try:
            trace = self._client.trace(
                name=name,
                session_id=session_id,
                input=input_summary,
                output=output_summary,
                metadata=metadata or {},
            )
            for step in steps:
                trace.span(
                    name=f"{step.agent}.{step.event}",
                    input=step.input_summary,
                    output=step.output_summary,
                    metadata={**step.metadata, "tool_name": step.tool_name, "cost_usd": step.cost_usd},
                )
            self._client.flush()
            self.trace_exports += 1
        except Exception:
            self.trace_export_errors += 1
            return

    def emit_eval_score(
        self, *, session_id: str, name: str, value: float, metadata: dict[str, Any] | None = None
    ) -> bool:
        if not self.enabled or not self._client:
            return False
        try:
            if hasattr(self._client, "create_score"):
                self._client.create_score(
                    name=name,
                    value=value,
                    session_id=session_id,
                    data_type="NUMERIC",
                    metadata=metadata or {},
                )
            else:
                self._client.score(name=name, value=value, trace_id=session_id, metadata=metadata or {})
            self._client.flush()
            self.score_exports += 1
            return True
        except Exception:
            self.score_export_errors += 1
            return False


def trace_metadata(steps: list[TraceStep]) -> dict[str, Any]:
    return {
        "events": [step.event for step in steps],
        "total_cost_usd": round(sum(step.cost_usd for step in steps), 8),
        "total_tokens_in": sum(step.tokens_in for step in steps),
        "total_tokens_out": sum(step.tokens_out for step in steps),
        "steps": [asdict(step) for step in steps],
    }

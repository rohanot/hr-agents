from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hcm_agent.models import TraceStep


class TraceRecorder:
    def __init__(self, log_dir: str | Path = "logs/traces"):
        self.log_dir = Path(log_dir)
        self.langfuse_enabled = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))

    def step(
        self,
        trace: list[TraceStep],
        *,
        event: str,
        agent: str,
        input_summary: str = "",
        output_summary: str = "",
        tool_name: str | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        metadata: dict[str, Any] | None = None,
        started_at: float | None = None,
    ) -> TraceStep:
        latency_ms = 0.0 if started_at is None else round((time.perf_counter() - started_at) * 1000, 2)
        item = TraceStep(
            event=event,
            agent=agent,
            input_summary=input_summary,
            output_summary=output_summary,
            tool_name=tool_name,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            metadata=metadata or {},
        )
        trace.append(item)
        return item

    def persist(self, session_id: str, trace: list[TraceStep]) -> Path:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{session_id}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            for step in trace:
                handle.write(json.dumps(asdict(step), default=str) + "\n")
        return path


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()) + len(text) // 20)


def estimate_cost_usd(tokens_in: int, tokens_out: int, model_tier: str) -> float:
    # Conservative local estimator for operator reporting. LiteLLM should be source of truth live.
    rates = {
        "router": (0.00000005, 0.00000008),
        "reasoning": (0.00000015, 0.00000060),
        "embedding": (0.00000002, 0.0),
    }
    input_rate, output_rate = rates.get(model_tier, rates["reasoning"])
    return round(tokens_in * input_rate + tokens_out * output_rate, 8)

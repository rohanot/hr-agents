from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RunStatus(str, Enum):
    COMPLETED = "completed"
    NEEDS_USER_INPUT = "needs_user_input"
    ESCALATED = "escalated"
    FAILED = "failed"


class HumanReviewStatus(str, Enum):
    NONE = "none"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    risk_level: str = "low"


@dataclass(frozen=True)
class OperationPack:
    name: str
    description: str
    intent_examples: tuple[str, ...]
    required_slots: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    policy_namespaces: tuple[str, ...]
    risk_level: str
    eval_cases: tuple[str, ...] = ()


@dataclass
class TraceStep:
    event: str
    agent: str
    input_summary: str = ""
    output_summary: str = ""
    tool_name: str | None = None
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Citation:
    source: str
    title: str
    namespace: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HumanReview:
    status: HumanReviewStatus = HumanReviewStatus.NONE
    reason: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    reviewer_notes: str = ""


@dataclass
class RunResult:
    status: RunStatus
    message: str
    operation: str
    session_id: str
    employee_id: str
    trace: list[TraceStep] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    tool_result: dict[str, Any] = field(default_factory=dict)
    human_review: HumanReview = field(default_factory=HumanReview)
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HumanReviewRecord:
    review_id: str
    status: HumanReviewStatus
    session_id: str
    employee_id: str
    operation: str
    reason: str
    payload: dict[str, Any] = field(default_factory=dict)
    trace: list[TraceStep] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    cost_usd: float = 0.0
    reviewer_notes: str = ""
    resume_payload: dict[str, Any] = field(default_factory=dict)

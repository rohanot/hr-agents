from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class AgentInput(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(default="operator-session", min_length=1)
    employee_id: str = Field(default="E001", min_length=1)


class ToolPayload(BaseModel):
    employee_id: str = Field(..., min_length=1)
    start_date: str | None = None
    days: int | None = Field(default=None, ge=1)
    month: str | None = None
    query: str | None = None
    candidate_name: str | None = None
    joining_date: str | None = None
    task: str | None = None

    def compact(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class HumanReviewDecisionInput(BaseModel):
    status: Literal["approved", "rejected"]
    reviewer_notes: str = ""
    edited_payload: dict[str, Any] = Field(default_factory=dict)


class DocumentUploadInput(BaseModel):
    filename: str = Field(..., min_length=1)
    namespace: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    uploaded_by: str = Field(default="hr-operator", min_length=1)

    @field_validator("namespace")
    @classmethod
    def normalize_namespace(cls, value: str) -> str:
        allowed = {"leave", "payroll", "onboarding", "policy_lookup", "general"}
        normalized = value.strip().lower()
        if normalized not in allowed:
            raise ValueError(f"namespace must be one of {sorted(allowed)}")
        return normalized

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, value: list[str]) -> list[str]:
        return [item.strip().lower() for item in value if item.strip()]


def pydantic_ai_available() -> bool:
    try:
        import pydantic_ai  # noqa: F401

        return True
    except Exception:
        return False

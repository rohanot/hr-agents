from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hcm_agent.harness import HCMHarness
from hcm_agent.models import RunStatus


@dataclass(frozen=True)
class EvalCase:
    name: str
    message: str
    expected_operation: str
    expected_status: RunStatus
    requires_citation: bool = False
    requires_tool: bool = False
    requires_hitl: bool = False


@dataclass
class EvalReport:
    total: int
    passed: int
    failed: int
    metrics: dict[str, float]
    failures: list[dict[str, Any]] = field(default_factory=list)


class EvaluationRunner:
    def __init__(self, harness: HCMHarness):
        self.harness = harness

    def run(self, cases: list[EvalCase]) -> EvalReport:
        failures: list[dict[str, Any]] = []
        routing_hits = 0
        grounded = 0
        grounding_total = 0
        tool_hits = 0
        tool_total = 0
        hitl_hits = 0
        hitl_total = 0

        for index, case in enumerate(cases, start=1):
            result = self.harness.run(case.message, session_id=f"eval-{index}", employee_id="E001")
            checks = [
                result.operation == case.expected_operation,
                result.status == case.expected_status,
            ]
            routing_hits += int(result.operation == case.expected_operation)

            if case.requires_citation:
                grounding_total += 1
                has_citation = bool(result.citations)
                grounded += int(has_citation)
                checks.append(has_citation)
            if case.requires_tool:
                tool_total += 1
                has_tool = bool(result.tool_result)
                tool_hits += int(has_tool)
                checks.append(has_tool)
            if case.requires_hitl:
                hitl_total += 1
                has_hitl = result.status == RunStatus.ESCALATED
                hitl_hits += int(has_hitl)
                checks.append(has_hitl)

            if not all(checks):
                failures.append(
                    {
                        "name": case.name,
                        "expected_operation": case.expected_operation,
                        "actual_operation": result.operation,
                        "expected_status": case.expected_status.value,
                        "actual_status": result.status.value,
                        "message": result.message,
                    }
                )

        total = len(cases)
        passed = total - len(failures)
        metrics = {
            "routing_accuracy": routing_hits / total if total else 0.0,
            "grounding_pass_rate": grounded / grounding_total if grounding_total else 1.0,
            "tool_success_rate": tool_hits / tool_total if tool_total else 1.0,
            "hitl_trigger_rate": hitl_hits / hitl_total if hitl_total else 1.0,
        }
        observability = getattr(self.harness, "observability", None)
        if observability:
            for name, value in metrics.items():
                observability.emit_eval_score(
                    session_id="offline-eval-suite",
                    name=name,
                    value=value,
                    metadata={"total": total, "failed": len(failures)},
                )
        return EvalReport(total=total, passed=passed, failed=len(failures), metrics=metrics, failures=failures)


def build_default_eval_cases() -> list[EvalCase]:
    return [
        EvalCase(
            name="leave_application",
            message="Apply for 2 days leave starting June 15",
            expected_operation="leave",
            expected_status=RunStatus.COMPLETED,
            requires_citation=True,
            requires_tool=True,
        ),
        EvalCase(
            name="leave_balance",
            message="Check my leave balance for June",
            expected_operation="leave",
            expected_status=RunStatus.COMPLETED,
            requires_citation=True,
            requires_tool=True,
        ),
        EvalCase(
            name="maternity_policy",
            message="What is our maternity leave policy?",
            expected_operation="policy_lookup",
            expected_status=RunStatus.COMPLETED,
            requires_citation=True,
        ),
        EvalCase(
            name="unknown_policy_hitl",
            message="What is the sabbatical policy for moon farming?",
            expected_operation="policy_lookup",
            expected_status=RunStatus.ESCALATED,
            requires_hitl=True,
        ),
        EvalCase(
            name="payroll_sensitive_hitl",
            message="Raise a payroll query because my May payslip tax deduction is wrong",
            expected_operation="payroll",
            expected_status=RunStatus.ESCALATED,
            requires_hitl=True,
        ),
        EvalCase(
            name="payslip_fetch_missing_month",
            message="Fetch my payslip",
            expected_operation="payroll",
            expected_status=RunStatus.NEEDS_USER_INPUT,
        ),
        EvalCase(
            name="onboarding_task_retry",
            message="Create onboarding task for laptop setup for Priya joining June 20",
            expected_operation="onboarding",
            expected_status=RunStatus.COMPLETED,
            requires_citation=True,
            requires_tool=True,
        ),
        EvalCase(
            name="onboarding_missing_slots",
            message="Create onboarding task",
            expected_operation="onboarding",
            expected_status=RunStatus.NEEDS_USER_INPUT,
        ),
    ]

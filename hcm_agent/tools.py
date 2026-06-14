from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ToolExecutionError(RuntimeError):
    def __init__(self, message: str, transient: bool = False):
        super().__init__(message)
        self.transient = transient


@dataclass
class MockHRISTools:
    onboarding_attempts: dict[str, int] = field(default_factory=dict)

    def execute(self, tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "check_leave_balance":
            return self.check_leave_balance(payload)
        if tool_name == "apply_leave":
            return self.apply_leave(payload)
        if tool_name == "fetch_payslip":
            return self.fetch_payslip(payload)
        if tool_name == "raise_payroll_query":
            return self.raise_payroll_query(payload)
        if tool_name == "get_onboarding_checklist":
            return self.get_onboarding_checklist(payload)
        if tool_name == "create_onboarding_task":
            return self.create_onboarding_task(payload)
        raise ToolExecutionError(f"Unknown tool: {tool_name}")

    @staticmethod
    def check_leave_balance(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "employee_id": payload["employee_id"],
            "available_days": 12,
            "as_of": "2026-06-14",
        }

    @staticmethod
    def apply_leave(payload: dict[str, Any]) -> dict[str, Any]:
        days = int(payload["days"])
        if days > 12:
            raise ToolExecutionError("Insufficient leave balance", transient=False)
        return {
            "leave_application_id": f"LV-{payload['employee_id']}-{payload['start_date']}",
            "employee_id": payload["employee_id"],
            "start_date": payload["start_date"],
            "days": days,
            "status": "submitted_for_manager_approval",
        }

    @staticmethod
    def fetch_payslip(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "employee_id": payload["employee_id"],
            "month": payload["month"],
            "gross_pay": 150000,
            "net_pay": 112000,
            "currency": "INR",
            "status": "available",
        }

    @staticmethod
    def raise_payroll_query(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "ticket_id": f"PAY-{payload['employee_id']}-{payload['month'].upper()}",
            "status": "pending_payroll_review",
        }

    @staticmethod
    def get_onboarding_checklist(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "candidate_name": payload.get("candidate_name", "new hire"),
            "tasks": [
                "laptop setup",
                "identity verification",
                "email and HRIS access",
                "buddy assignment",
            ],
        }

    def create_onboarding_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        key = f"{payload.get('candidate_name')}:{payload.get('task')}"
        attempts = self.onboarding_attempts.get(key, 0)
        self.onboarding_attempts[key] = attempts + 1
        if attempts == 0:
            raise ToolExecutionError("Onboarding task service timed out", transient=True)
        return {
            "task_id": f"ONB-{payload['candidate_name'].upper()}-{self.onboarding_attempts[key]}",
            "candidate_name": payload["candidate_name"],
            "joining_date": payload["joining_date"],
            "task": payload["task"],
            "status": "created",
        }

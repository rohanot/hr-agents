from __future__ import annotations

from dataclasses import dataclass

from hcm_agent.models import OperationPack


@dataclass
class OperationRegistry:
    packs: dict[str, OperationPack]

    def get(self, name: str) -> OperationPack:
        return self.packs[name]

    def all(self) -> list[OperationPack]:
        return list(self.packs.values())

    def classify(self, text: str, previous_operation: str | None = None) -> OperationPack:
        lowered = text.lower()
        if _looks_like_policy_question(lowered) and not _looks_like_action_request(lowered):
            return self.get("policy_lookup")

        scores: dict[str, int] = {}
        for pack in self.all():
            score = 0
            for example in pack.intent_examples:
                score += sum(1 for token in _tokens(example) if token in lowered)
            score += sum(3 for token in _operation_keywords(pack.name) if token in lowered)
            scores[pack.name] = score

        best_name = max(scores, key=scores.get)
        if previous_operation and self._looks_like_slot_followup(lowered) and scores[best_name] <= 0:
            return self.get(previous_operation)
        if scores[best_name] <= 0:
            return self.get("policy_lookup")
        return self.get(best_name)

    @staticmethod
    def _looks_like_slot_followup(text: str) -> bool:
        return any(month in text for month in _MONTHS) or any(ch.isdigit() for ch in text)


def build_default_registry() -> OperationRegistry:
    packs = {
        "leave": OperationPack(
            name="leave",
            description="Leave balance checks and leave applications.",
            intent_examples=(
                "apply for leave",
                "leave balance",
                "vacation days",
                "annual leave",
                "sick leave",
            ),
            required_slots=("start_date", "days"),
            allowed_tools=("check_leave_balance", "apply_leave"),
            policy_namespaces=("leave",),
            risk_level="medium",
            eval_cases=("Apply for 3 days leave starting June 15",),
        ),
        "payroll": OperationPack(
            name="payroll",
            description="Payslip lookup and payroll query escalation.",
            intent_examples=(
                "fetch payslip",
                "salary slip",
                "payroll query",
                "tax deduction",
                "reimbursement",
            ),
            required_slots=("month",),
            allowed_tools=("fetch_payslip", "raise_payroll_query"),
            policy_namespaces=("payroll",),
            risk_level="high",
            eval_cases=("Raise a payroll query for my May payslip",),
        ),
        "onboarding": OperationPack(
            name="onboarding",
            description="New hire onboarding checklist and task creation.",
            intent_examples=(
                "onboarding task",
                "new hire",
                "joining checklist",
                "laptop setup",
                "create onboarding",
            ),
            required_slots=("candidate_name", "joining_date", "task"),
            allowed_tools=("get_onboarding_checklist", "create_onboarding_task"),
            policy_namespaces=("onboarding",),
            risk_level="medium",
            eval_cases=("Create onboarding task for laptop setup for Priya joining June 20",),
        ),
        "policy_lookup": OperationPack(
            name="policy_lookup",
            description="Grounded answers over HR policy documents.",
            intent_examples=(
                "what is policy",
                "maternity leave policy",
                "payroll policy",
                "onboarding policy",
                "company policy",
            ),
            required_slots=("question",),
            allowed_tools=(),
            policy_namespaces=("leave", "payroll", "onboarding"),
            risk_level="low",
            eval_cases=("What is our maternity leave policy?",),
        ),
    }
    return OperationRegistry(packs=packs)


def _tokens(text: str) -> set[str]:
    return {token.strip(".,?!").lower() for token in text.split() if len(token) >= 4}


def _operation_keywords(name: str) -> tuple[str, ...]:
    return {
        "leave": ("leave", "vacation", "absence"),
        "payroll": ("payroll", "payslip", "salary", "tax", "deduction"),
        "onboarding": ("onboarding", "joining", "laptop", "new hire"),
        "policy_lookup": ("policy", "entitlement", "maternity", "handbook"),
    }.get(name, ())


def _looks_like_policy_question(text: str) -> bool:
    question_starters = ("what ", "when ", "where ", "who ", "which ", "how ", "can ")
    question_markers = (
        "policy",
        "entitlement",
        "eligible",
        "eligibility",
        "available",
        "according to",
        "reimbursement",
        "reimburse",
        "approved remote work",
        "can an employee",
    )
    return (
        text.strip().endswith("?") or text.startswith(question_starters)
    ) and any(marker in text for marker in question_markers)


def _looks_like_action_request(text: str) -> bool:
    words = _tokens(text)
    action_markers = (
        "apply",
        "create",
        "fetch",
        "download",
        "raise",
        "submit",
        "update",
        "correct",
        "fix",
        "approve",
        "reject",
        "resume",
    )
    return any(marker in words for marker in action_markers)


_MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

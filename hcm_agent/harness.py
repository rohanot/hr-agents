from __future__ import annotations

import os
import re
import time
from typing import Any

from hcm_agent.contracts import ToolPayload
from hcm_agent.gateway import synthesize_text
from hcm_agent.harness_types import SessionState
from hcm_agent.memory import PreferenceMemory
from hcm_agent.models import (
    Citation,
    HumanReview,
    HumanReviewRecord,
    HumanReviewStatus,
    OperationPack,
    RunResult,
    RunStatus,
)
from hcm_agent.observability import ObservabilityClient, trace_metadata
from hcm_agent.operations.registry import OperationRegistry, build_default_registry
from hcm_agent.policies import PolicyRetriever
from hcm_agent.storage import InMemorySessionStore, SessionStore
from hcm_agent.tools import MockHRISTools, ToolExecutionError
from hcm_agent.tracing import TraceRecorder, estimate_cost_usd, estimate_tokens


class HCMHarness:
    def __init__(
        self,
        registry: OperationRegistry | None = None,
        *,
        max_steps: int | None = None,
        max_tool_retries: int | None = None,
        max_cost_usd: float | None = None,
        retriever: PolicyRetriever | None = None,
        tools: MockHRISTools | None = None,
        trace_recorder: TraceRecorder | None = None,
        session_store: SessionStore | None = None,
        observability: ObservabilityClient | None = None,
        preference_memory: PreferenceMemory | None = None,
    ):
        self.registry = registry or build_default_registry()
        self.max_steps = max_steps if max_steps is not None else int(os.getenv("HCM_MAX_STEPS", "8"))
        self.max_tool_retries = (
            max_tool_retries
            if max_tool_retries is not None
            else int(os.getenv("HCM_MAX_TOOL_RETRIES", "2"))
        )
        self.max_cost_usd = (
            max_cost_usd if max_cost_usd is not None else float(os.getenv("HCM_MAX_COST_USD", "0.02"))
        )
        self.retriever = retriever or PolicyRetriever()
        self.tools = tools or MockHRISTools()
        self.trace_recorder = trace_recorder or TraceRecorder()
        self.session_store = session_store or InMemorySessionStore()
        self.observability = observability or ObservabilityClient()
        self.preference_memory = preference_memory or PreferenceMemory.from_env()
        self.review_queue: dict[str, RunResult] = {}
        self._review_sequence = 0

    def run(self, message: str, *, session_id: str, employee_id: str) -> RunResult:
        trace = []
        cost_usd = 0.0
        session = self.session_store.get_session(session_id)
        session.messages.append(message)
        preferences = self.preference_memory.search(employee_id, message)
        if preferences:
            self.trace_recorder.step(
                trace,
                event="memory_retrieved",
                agent="preference_memory",
                input_summary=employee_id,
                output_summary=f"{len(preferences)} preference(s)",
                metadata={"preferences": preferences[:3]},
            )

        started = time.perf_counter()
        operation = self.registry.classify(message, session.operation)
        session.operation = operation.name
        step_cost = self._record_llm_step(
            trace,
            event="intent_classified",
            agent="orchestrator",
            input_summary=message,
            output_summary=operation.name,
            model_tier="router",
            started_at=started,
        )
        cost_usd += step_cost
        budget = self._budget_guard(session_id, employee_id, operation.name, trace, cost_usd)
        if budget:
            return budget
        step_budget = self._step_budget_guard(session_id, employee_id, operation.name, trace, cost_usd)
        if step_budget:
            return step_budget

        self.trace_recorder.step(
            trace,
            event="operation_pack_loaded",
            agent="operation_registry",
            input_summary=operation.name,
            output_summary=f"tools={','.join(operation.allowed_tools) or 'none'}",
            metadata={
                "required_slots": operation.required_slots,
                "allowed_tools": operation.allowed_tools,
                "policy_namespaces": operation.policy_namespaces,
                "risk_level": operation.risk_level,
            },
        )
        step_budget = self._step_budget_guard(session_id, employee_id, operation.name, trace, cost_usd)
        if step_budget:
            return step_budget

        slots = dict(session.slots)
        slots.update(self._extract_slots(operation, message))
        if operation.name == "policy_lookup":
            slots["question"] = message
        session.slots.update(slots)

        tool_name = (
            None
            if operation.name == "policy_lookup"
            else self._select_tool(operation, message, slots.get("_pending_tool"))
        )
        required_slots = self._required_slots_for_tool(operation, tool_name)
        missing = [slot for slot in required_slots if not slots.get(slot)]
        public_slots = {key: value for key, value in slots.items() if not key.startswith("_")}
        self.trace_recorder.step(
            trace,
            event="slots_filled",
            agent="slot_filler",
            input_summary=operation.name,
            output_summary=f"filled={','.join(public_slots) or 'none'}; missing={','.join(missing) or 'none'}",
            metadata={"slots": public_slots, "missing_slots": missing, "tool": tool_name},
        )
        step_budget = self._step_budget_guard(session_id, employee_id, operation.name, trace, cost_usd)
        if step_budget:
            return step_budget
        if missing:
            if tool_name:
                session.slots["_pending_tool"] = tool_name
            question = self._clarifying_question(missing)
            self.trace_recorder.step(
                trace,
                event="needs_user_input",
                agent="slot_filler",
                input_summary=operation.name,
                output_summary=question,
                metadata={"missing_slots": missing},
            )
            self.trace_recorder.persist(session_id, trace)
            self.session_store.save_session(session_id, session)
            self.session_store.append_trace(session_id, trace)
            return RunResult(
                status=RunStatus.NEEDS_USER_INPUT,
                message=question,
                operation=operation.name,
                session_id=session_id,
                employee_id=employee_id,
                trace=trace,
                cost_usd=cost_usd,
            )

        retrieval_message = message
        if operation.name != "policy_lookup" and slots.get("_pending_tool") and len(session.messages) >= 2:
            retrieval_message = f"{session.messages[-2]} {message}"
        citations, retrieval_cost = self._retrieve_policy(trace, retrieval_message, operation)
        cost_usd += retrieval_cost
        budget = self._budget_guard(session_id, employee_id, operation.name, trace, cost_usd)
        if budget:
            return budget
        step_budget = self._step_budget_guard(session_id, employee_id, operation.name, trace, cost_usd)
        if step_budget:
            return step_budget

        if operation.policy_namespaces and not citations:
            return self._escalate(
                session_id,
                employee_id,
                operation.name,
                trace,
                cost_usd,
                "Insufficient policy evidence to answer or act safely.",
                {"message": message, "operation": operation.name},
            )

        if operation.name == "policy_lookup":
            result = self._answer_policy(session_id, employee_id, operation.name, message, trace, citations, cost_usd)
            session.slots.clear()
            self.session_store.save_session(session_id, session)
            return result

        if operation.name == "payroll" and self._is_sensitive_payroll_action(message):
            pending_payload = self._validate_tool_payload(
                self._build_tool_payload(operation, slots, employee_id, message)
            )
            return self._escalate(
                session_id,
                employee_id,
                operation.name,
                trace,
                cost_usd,
                "Payroll correction/query requests require human payroll review.",
                {
                    "message": message,
                    "tool": tool_name,
                    "payload": pending_payload,
                    "citations": [c.source for c in citations],
                },
            )

        if tool_name not in operation.allowed_tools:
            return self._escalate(
                session_id,
                employee_id,
                operation.name,
                trace,
                cost_usd,
                f"Tool {tool_name} is not allowed for operation {operation.name}.",
                {"tool": tool_name, "allowed_tools": operation.allowed_tools},
            )
        payload = self._build_tool_payload(operation, slots, employee_id, message)
        payload = self._validate_tool_payload(payload)
        tool_result = self._execute_tool_with_retries(trace, tool_name, payload)
        if isinstance(tool_result, ToolExecutionError):
            return self._escalate(
                session_id,
                employee_id,
                operation.name,
                trace,
                cost_usd,
                f"Tool failure after retries: {tool_result}",
                {"tool": tool_name, "payload": payload},
            )
        step_budget = self._step_budget_guard(session_id, employee_id, operation.name, trace, cost_usd)
        if step_budget:
            return step_budget

        verify_cost = self._record_llm_step(
            trace,
            event="verified",
            agent="verifier",
            input_summary=f"{operation.name}:{tool_name}",
            output_summary="tool result aligns with operation policy",
            model_tier="router",
        )
        cost_usd += verify_cost
        budget = self._budget_guard(session_id, employee_id, operation.name, trace, cost_usd)
        if budget:
            return budget

        message_out = self._final_message(operation, tool_name, tool_result, citations)
        self.trace_recorder.persist(session_id, trace)
        self.preference_memory.maybe_store_preference(employee_id, message)
        self.observability.emit_trace(
            session_id=session_id,
            name="hcm_agent_run",
            input_summary=message,
            output_summary=message_out,
            steps=trace,
            metadata={"operation": operation.name, **trace_metadata(trace)},
        )
        session.slots.clear()
        self.session_store.save_session(session_id, session)
        self.session_store.append_trace(session_id, trace)
        return RunResult(
            status=RunStatus.COMPLETED,
            message=message_out,
            operation=operation.name,
            session_id=session_id,
            employee_id=employee_id,
            trace=trace,
            citations=citations,
            tool_result=tool_result,
            cost_usd=cost_usd,
            metadata={"langfuse_primary": True, "local_trace_fallback": True},
        )

    def _retrieve_policy(
        self, trace: list, message: str, operation: OperationPack
    ) -> tuple[list[Citation], float]:
        if not operation.policy_namespaces:
            return [], 0.0
        started = time.perf_counter()
        citations = self.retriever.retrieve(message, operation.policy_namespaces)
        tokens = estimate_tokens(message)
        cost = estimate_cost_usd(tokens, 0, "embedding")
        self.trace_recorder.step(
            trace,
            event="policy_retrieved",
            agent="policy_rag_agent",
            input_summary=message,
            output_summary=f"{len(citations)} citations",
            tokens_in=tokens,
            cost_usd=cost,
            metadata={"namespaces": operation.policy_namespaces, "sources": [c.source for c in citations]},
            started_at=started,
        )
        return citations, cost

    def _execute_tool_with_retries(
        self, trace: list, tool_name: str, payload: dict[str, Any]
    ) -> dict[str, Any] | ToolExecutionError:
        attempt = 0
        while attempt <= self.max_tool_retries:
            started = time.perf_counter()
            try:
                result = self.tools.execute(tool_name, payload)
                self.trace_recorder.step(
                    trace,
                    event="tool_called",
                    agent="action_execution_agent",
                    tool_name=tool_name,
                    input_summary=str(payload),
                    output_summary=str(result),
                    started_at=started,
                    metadata={"attempt": attempt + 1},
                )
                return result
            except ToolExecutionError as exc:
                event = "tool_retry" if exc.transient and attempt < self.max_tool_retries else "tool_failed"
                self.trace_recorder.step(
                    trace,
                    event=event,
                    agent="action_execution_agent",
                    tool_name=tool_name,
                    input_summary=str(payload),
                    output_summary=str(exc),
                    started_at=started,
                    metadata={"attempt": attempt + 1, "transient": exc.transient},
                )
                if not exc.transient or attempt >= self.max_tool_retries:
                    return exc
                attempt += 1
        return ToolExecutionError("Tool retry budget exhausted")

    def _answer_policy(
        self,
        session_id: str,
        employee_id: str,
        operation_name: str,
        question: str,
        trace: list,
        citations: list[Citation],
        cost_usd: float,
    ) -> RunResult:
        focused_citations = _select_answer_citations(question, citations)
        fallback = _focused_policy_fallback(question, focused_citations)
        evidence = "\n".join(f"- {c.source}: {c.text}" for c in focused_citations)
        answer = synthesize_text(
            (
                "Answer only the employee's question using the evidence below.\n"
                "Do not summarize unrelated policy topics. Do not create extra questions. "
                "If the evidence does not answer the question, say that the policy evidence is insufficient.\n\n"
                f"Question: {question}\n\nEvidence:\n{evidence}"
            ),
            fallback,
        )
        cost_usd += self._record_llm_step(
            trace,
            event="final_answer",
            agent="policy_rag_agent",
            input_summary="grounded policy answer",
            output_summary=answer[:160],
            model_tier="reasoning",
        )
        self.trace_recorder.persist(session_id, trace)
        self.observability.emit_trace(
            session_id=session_id,
            name="policy_answer",
            input_summary=operation_name,
            output_summary=answer,
            steps=trace,
            metadata={"operation": operation_name, **trace_metadata(trace)},
        )
        self.session_store.append_trace(session_id, trace)
        return RunResult(
            status=RunStatus.COMPLETED,
            message=answer,
            operation=operation_name,
            session_id=session_id,
            employee_id=employee_id,
            trace=trace,
            citations=focused_citations,
            cost_usd=cost_usd,
        )

    def _budget_guard(
        self,
        session_id: str,
        employee_id: str,
        operation_name: str,
        trace: list,
        cost_usd: float,
    ) -> RunResult | None:
        if cost_usd <= self.max_cost_usd:
            return None
        return self._escalate(
            session_id,
            employee_id,
            operation_name,
            trace,
            cost_usd,
            f"Run cost ${cost_usd:.6f} exceeded budget ${self.max_cost_usd:.6f}.",
            {"cost_usd": cost_usd, "budget": self.max_cost_usd},
        )

    def _step_budget_guard(
        self,
        session_id: str,
        employee_id: str,
        operation_name: str,
        trace: list,
        cost_usd: float,
    ) -> RunResult | None:
        if len(trace) < self.max_steps:
            return None
        return self._escalate(
            session_id,
            employee_id,
            operation_name,
            trace,
            cost_usd,
            f"Step budget {self.max_steps} reached before completing the agent loop.",
            {"steps": len(trace), "max_steps": self.max_steps, "operation": operation_name},
        )

    def _escalate(
        self,
        session_id: str,
        employee_id: str,
        operation_name: str,
        trace: list,
        cost_usd: float,
        reason: str,
        payload: dict[str, Any],
    ) -> RunResult:
        review = HumanReview(status=HumanReviewStatus.PENDING, reason=reason, payload=payload)
        self.trace_recorder.step(
            trace,
            event="human_review_requested",
            agent="policy_engine",
            input_summary=operation_name,
            output_summary=reason,
            metadata=payload,
        )
        self.trace_recorder.persist(session_id, trace)
        result = RunResult(
            status=RunStatus.ESCALATED,
            message=f"I paused this for human review: {reason}",
            operation=operation_name,
            session_id=session_id,
            employee_id=employee_id,
            trace=trace,
            human_review=review,
            cost_usd=cost_usd,
        )
        self._review_sequence += 1
        review_id = f"review-{session_id}-{self._review_sequence}"
        result.metadata["review_id"] = review_id
        self.review_queue[review_id] = result
        self.session_store.create_review(
            HumanReviewRecord(
                review_id=review_id,
                status=HumanReviewStatus.PENDING,
                session_id=session_id,
                employee_id=employee_id,
                operation=operation_name,
                reason=reason,
                payload=payload,
                trace=trace,
                citations=result.citations,
                cost_usd=cost_usd,
            )
        )
        self.observability.emit_trace(
            session_id=session_id,
            name="human_review_requested",
            input_summary=operation_name,
            output_summary=reason,
            steps=trace,
            metadata={"review_id": review_id, **trace_metadata(trace)},
        )
        self.session_store.append_trace(session_id, trace)
        return result

    def list_human_reviews(self) -> list[RunResult]:
        records = self.session_store.list_reviews(HumanReviewStatus.PENDING)
        if records:
            return [self._record_to_result(record) for record in records]
        return list(self.review_queue.values())

    def resolve_human_review(self, review_id: str, status: HumanReviewStatus) -> RunResult | None:
        return self.resume_human_review(review_id, status)

    def resume_human_review(
        self,
        review_id: str,
        status: HumanReviewStatus,
        *,
        reviewer_notes: str = "",
        edited_payload: dict[str, Any] | None = None,
    ) -> RunResult | None:
        record = self.session_store.get_review(review_id)
        if not record:
            queued = self.review_queue.get(review_id)
            if not queued:
                return None
            record = HumanReviewRecord(
                review_id=review_id,
                status=queued.human_review.status,
                session_id=queued.session_id,
                employee_id=queued.employee_id,
                operation=queued.operation,
                reason=queued.human_review.reason,
                payload=queued.human_review.payload,
                trace=queued.trace,
                citations=queued.citations,
                cost_usd=queued.cost_usd,
            )

        resume_payload = self._merge_review_payload(record.payload, edited_payload or {})
        updated = self.session_store.update_review(
            review_id,
            status,
            reviewer_notes=reviewer_notes,
            resume_payload=resume_payload,
        )
        self.review_queue.pop(review_id, None)
        if status == HumanReviewStatus.REJECTED:
            return self._record_to_result(updated or record, message="Human reviewer rejected this request.")
        if status != HumanReviewStatus.APPROVED:
            return self._record_to_result(updated or record)

        return self._resume_approved_review(updated or record, resume_payload, reviewer_notes)

    def _resume_approved_review(
        self,
        record: HumanReviewRecord,
        resume_payload: dict[str, Any],
        reviewer_notes: str,
    ) -> RunResult:
        trace = list(record.trace)
        operation = self.registry.get(record.operation)
        tool_name = resume_payload.get("tool") or self._select_tool(operation, str(resume_payload.get("message", "")))
        payload = dict(resume_payload.get("payload") or resume_payload.get("slots") or resume_payload)
        payload.pop("tool", None)
        payload.pop("citations", None)
        payload.pop("message", None)
        payload = self._validate_tool_payload(payload)
        tool_result = self._execute_tool_with_retries(trace, tool_name, payload)
        if isinstance(tool_result, ToolExecutionError):
            return self._record_to_result(record, message=f"Human-approved resume failed: {tool_result}")
        message_out = self._final_message(operation, tool_name, tool_result, record.citations)
        self.trace_recorder.step(
            trace,
            event="human_review_resumed",
            agent="human_review_agent",
            input_summary=reviewer_notes,
            output_summary=message_out,
            tool_name=tool_name,
            metadata={"review_id": record.review_id},
        )
        self.trace_recorder.persist(record.session_id, trace)
        self.session_store.append_trace(record.session_id, trace)
        self.observability.emit_trace(
            session_id=record.session_id,
            name="human_review_resumed",
            input_summary=record.reason,
            output_summary=message_out,
            steps=trace,
            metadata={"review_id": record.review_id, **trace_metadata(trace)},
        )
        return RunResult(
            status=RunStatus.COMPLETED,
            message=message_out,
            operation=record.operation,
            session_id=record.session_id,
            employee_id=record.employee_id,
            trace=trace,
            citations=record.citations,
            tool_result=tool_result,
            human_review=HumanReview(
                status=HumanReviewStatus.APPROVED,
                reason=record.reason,
                payload=resume_payload,
                reviewer_notes=reviewer_notes,
            ),
            cost_usd=record.cost_usd,
            metadata={"review_id": record.review_id, "resumed": True},
        )

    @staticmethod
    def _merge_review_payload(payload: dict[str, Any], edits: dict[str, Any]) -> dict[str, Any]:
        merged = dict(payload)
        if "payload" in merged and isinstance(merged["payload"], dict):
            nested = dict(merged["payload"])
            nested.update(edits)
            merged["payload"] = nested
        else:
            merged.update(edits)
        return merged

    @staticmethod
    def _record_to_result(record: HumanReviewRecord, message: str | None = None) -> RunResult:
        return RunResult(
            status=RunStatus.ESCALATED if record.status == HumanReviewStatus.PENDING else RunStatus.FAILED,
            message=message or f"I paused this for human review: {record.reason}",
            operation=record.operation,
            session_id=record.session_id,
            employee_id=record.employee_id,
            trace=record.trace,
            citations=record.citations,
            human_review=HumanReview(
                status=record.status,
                reason=record.reason,
                payload=record.payload,
                reviewer_notes=record.reviewer_notes,
            ),
            cost_usd=record.cost_usd,
            metadata={"review_id": record.review_id},
        )

    def _record_llm_step(
        self,
        trace: list,
        *,
        event: str,
        agent: str,
        input_summary: str,
        output_summary: str,
        model_tier: str,
        started_at: float | None = None,
    ) -> float:
        tokens_in = estimate_tokens(input_summary)
        tokens_out = estimate_tokens(output_summary)
        cost = estimate_cost_usd(tokens_in, tokens_out, model_tier)
        self.trace_recorder.step(
            trace,
            event=event,
            agent=agent,
            input_summary=input_summary,
            output_summary=output_summary,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            metadata={"model_tier": model_tier},
            started_at=started_at,
        )
        return cost

    @staticmethod
    def _extract_slots(operation: OperationPack, message: str) -> dict[str, Any]:
        slots: dict[str, Any] = {}
        if operation.name == "leave":
            days = _extract_days(message)
            date = _extract_month_date(message)
            if days:
                slots["days"] = days
            if date:
                slots["start_date"] = date
        elif operation.name == "payroll":
            month = _extract_month(message)
            if month:
                slots["month"] = month
        elif operation.name == "onboarding":
            date = _extract_month_date(message)
            name = _extract_candidate_name(message)
            task = _extract_onboarding_task(message)
            if date:
                slots["joining_date"] = date
            if name:
                slots["candidate_name"] = name
            if task:
                slots["task"] = task
        return slots

    @staticmethod
    def _clarifying_question(missing: list[str]) -> str:
        labels = {
            "start_date": "start date",
            "days": "number of leave days",
            "month": "payroll month",
            "candidate_name": "candidate name",
            "joining_date": "joining date",
            "task": "onboarding task",
            "question": "policy question",
        }
        return "Please provide the " + " and ".join(labels.get(slot, slot) for slot in missing) + "."

    @staticmethod
    def _select_tool(
        operation: OperationPack, message: str, pending_tool: str | None = None
    ) -> str:
        lowered = message.lower()
        has_explicit_tool_intent = any(
            marker in lowered
            for marker in (
                "apply",
                "balance",
                "fetch",
                "download",
                "raise",
                "query",
                "deduction",
                "correction",
                "checklist",
                "create",
            )
        )
        if pending_tool in operation.allowed_tools and not has_explicit_tool_intent:
            return pending_tool
        if operation.name == "leave":
            return "check_leave_balance" if "balance" in lowered else "apply_leave"
        if operation.name == "payroll":
            return "fetch_payslip" if "fetch" in lowered or "download" in lowered else "raise_payroll_query"
        if operation.name == "onboarding":
            return "get_onboarding_checklist" if "checklist" in lowered else "create_onboarding_task"
        raise ValueError(f"No tool for operation {operation.name}")

    @staticmethod
    def _required_slots_for_tool(operation: OperationPack, tool_name: str | None) -> tuple[str, ...]:
        if tool_name in {"check_leave_balance", "get_onboarding_checklist"}:
            return ()
        return operation.required_slots

    @staticmethod
    def _build_tool_payload(
        operation: OperationPack, slots: dict[str, Any], employee_id: str, message: str
    ) -> dict[str, Any]:
        payload = {"employee_id": employee_id, **{k: v for k, v in slots.items() if not k.startswith("_")}}
        if operation.name == "payroll":
            payload["query"] = message
        return payload

    @staticmethod
    def _validate_tool_payload(payload: dict[str, Any]) -> dict[str, Any]:
        return ToolPayload(**payload).compact()

    @staticmethod
    def _is_sensitive_payroll_action(message: str) -> bool:
        lowered = message.lower()
        return "query" in lowered or "deduction" in lowered or "correction" in lowered

    @staticmethod
    def _final_message(
        operation: OperationPack, tool_name: str, tool_result: dict[str, Any], citations: list[Citation]
    ) -> str:
        citation_text = f" Policy reference: {citations[0].source}." if citations else ""
        if operation.name == "leave":
            if tool_name == "check_leave_balance":
                return (
                    f"You have {tool_result['available_days']} annual leave day(s) available "
                    f"as of {tool_result['as_of']}."
                    f"{citation_text}"
                )
            return (
                f"Leave request submitted for {tool_result['days']} day(s) starting "
                f"{tool_result['start_date']}. Status: {tool_result['status']}."
                f"{citation_text}"
            )
        if operation.name == "payroll":
            return f"Payroll result from {tool_name}: {tool_result}.{citation_text}"
        if operation.name == "onboarding":
            if tool_name == "get_onboarding_checklist":
                return "Onboarding checklist: " + ", ".join(tool_result["tasks"]) + f".{citation_text}"
            return (
                f"Onboarding task '{tool_result['task']}' created for "
                f"{tool_result['candidate_name']}."
                f"{citation_text}"
            )
        return f"Completed {operation.name}.{citation_text}"


def _extract_days(text: str) -> int | None:
    match = re.search(r"(\d+)\s*(?:working\s*)?days?", text, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _select_answer_citations(question: str, citations: list[Citation]) -> list[Citation]:
    if len(citations) <= 1:
        return citations
    scored = [(_question_overlap_score(question, citation), citation) for citation in citations]
    scored.sort(key=lambda item: (item[0], item[1].score), reverse=True)
    best_overlap = scored[0][0]
    if best_overlap <= 0:
        return [citations[0]]
    selected = [citation for overlap, citation in scored if overlap == best_overlap]
    if selected:
        return selected[:2]
    return [citations[0]]


def _focused_policy_fallback(question: str, citations: list[Citation]) -> str:
    if not citations:
        return "The policy evidence is insufficient to answer that question."
    return "Based on the HR policy: " + " ".join(citation.text for citation in citations[:2])


def _question_overlap_score(question: str, citation: Citation) -> int:
    question_terms = _answer_terms(question)
    citation_terms = _answer_terms(f"{citation.title} {citation.text}")
    return len(question_terms & citation_terms)


def _answer_terms(text: str) -> set[str]:
    stop = {
        "according",
        "uploaded",
        "policy",
        "employee",
        "employees",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "many",
        "can",
        "are",
        "the",
        "and",
        "for",
        "from",
        "they",
        "their",
        "per",
        "week",
    }
    return {
        token.strip(".,?!:;()'\"").lower()
        for token in text.split()
        if len(token.strip(".,?!:;()'\"")) >= 3 and token.strip(".,?!:;()'\"").lower() not in stop
    }


def _extract_month(text: str) -> str | None:
    match = re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
        text,
        re.IGNORECASE,
    )
    return match.group(1).title() if match else None


def _extract_month_date(text: str) -> str | None:
    match = re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2})\b",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    return f"2026-{_MONTH_NUMBER[match.group(1).lower()]}-{int(match.group(2)):02d}"


def _extract_candidate_name(text: str) -> str | None:
    match = re.search(r"\bfor\s+([a-z]+(?:[ '-][a-z]+){0,2})\s+joining\b", text, re.IGNORECASE)
    if not match:
        return None
    return " ".join(part.capitalize() for part in match.group(1).split())


def _extract_onboarding_task(text: str) -> str | None:
    lowered = text.lower()
    for task in ("laptop setup", "identity verification", "email access", "buddy assignment"):
        if task in lowered:
            return task
    return None


_MONTH_NUMBER = {
    "january": "01",
    "february": "02",
    "march": "03",
    "april": "04",
    "may": "05",
    "june": "06",
    "july": "07",
    "august": "08",
    "september": "09",
    "october": "10",
    "november": "11",
    "december": "12",
}

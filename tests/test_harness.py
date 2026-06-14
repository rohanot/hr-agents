import unittest
from copy import deepcopy
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hcm_agent.harness import HCMHarness
from hcm_agent.harness_types import SessionState
from hcm_agent.models import Citation, HumanReviewStatus, RunStatus
from hcm_agent.models import OperationPack
from hcm_agent.operations.registry import build_default_registry
from hcm_agent.tracing import TraceRecorder


class HCMHarnessTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.harness = HCMHarness(
            registry=build_default_registry(),
            trace_recorder=TraceRecorder(log_dir=self.temp_dir.name),
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_routes_leave_request_and_executes_tool_with_policy_evidence(self):
        result = self.harness.run(
            "I want to apply for 3 days leave starting June 15",
            session_id="s-leave",
            employee_id="E001",
        )

        self.assertEqual(result.status, RunStatus.COMPLETED)
        self.assertEqual(result.operation, "leave")
        self.assertIn("leave_application_id", result.tool_result)
        self.assertGreaterEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0].title, "Annual leave eligibility")
        self.assertTrue(any(step.agent == "policy_rag_agent" for step in result.trace))
        self.assertTrue(any(step.tool_name == "apply_leave" for step in result.trace))

    def test_successful_action_trace_exposes_bounded_agent_loop_stages(self):
        result = self.harness.run(
            "Apply for 1 day leave starting June 15",
            session_id="s-loop-trace",
            employee_id="E001",
        )

        events = [step.event for step in result.trace]
        self.assertEqual(result.status, RunStatus.COMPLETED)
        for expected in (
            "intent_classified",
            "operation_pack_loaded",
            "slots_filled",
            "policy_retrieved",
            "tool_called",
            "verified",
        ):
            self.assertIn(expected, events)
        self.assertLess(events.index("intent_classified"), events.index("operation_pack_loaded"))
        self.assertLess(events.index("operation_pack_loaded"), events.index("slots_filled"))
        self.assertLess(events.index("slots_filled"), events.index("policy_retrieved"))
        self.assertLess(events.index("policy_retrieved"), events.index("tool_called"))
        self.assertLess(events.index("tool_called"), events.index("verified"))

    def test_missing_required_slots_returns_clarifying_question_and_persists_context(self):
        first = self.harness.run("Apply for leave", session_id="s-missing", employee_id="E001")

        self.assertEqual(first.status, RunStatus.NEEDS_USER_INPUT)
        self.assertIn("start date", first.message.lower())

        second = self.harness.run("June 15 for 2 days", session_id="s-missing", employee_id="E001")

        self.assertEqual(second.status, RunStatus.COMPLETED)
        self.assertEqual(second.operation, "leave")
        self.assertEqual(second.tool_result["days"], 2)

    def test_policy_lookup_refuses_to_invent_without_evidence(self):
        result = self.harness.run(
            "What is the company policy on sabbatical for moon farming?",
            session_id="s-policy",
            employee_id="E001",
        )

        self.assertEqual(result.status, RunStatus.ESCALATED)
        self.assertEqual(result.human_review.status, HumanReviewStatus.PENDING)
        self.assertIn("policy evidence", result.human_review.reason.lower())

    def test_policy_lookup_answers_only_the_asked_question(self):
        class StaticRetriever:
            def retrieve(self, *args, **kwargs):
                return [
                    Citation(
                        source="flexible_work_policy_2026.md#Remote Work Eligibility:chunk-1-1",
                        title="Remote Work Eligibility",
                        namespace="leave",
                        text=(
                            "Employees who have completed 90 days of service may request up to "
                            "2 remote work days per week."
                        ),
                        score=0.558,
                        metadata={"filename": "flexible_work_policy_2026.md"},
                    ),
                    Citation(
                        source="flexible_work_policy_2026.md#Emergency Connectivity Support:chunk-3-1",
                        title="Emergency Connectivity Support",
                        namespace="leave",
                        text=(
                            "The company reimburses up to INR 1,500 per month for temporary "
                            "coworking space or mobile hotspot costs."
                        ),
                        score=0.501,
                        metadata={"filename": "flexible_work_policy_2026.md"},
                    ),
                ]

        harness = HCMHarness(
            retriever=StaticRetriever(),
            trace_recorder=TraceRecorder(log_dir=self.temp_dir.name),
        )
        captured = {}

        def fake_synthesize(prompt, fallback, **kwargs):
            captured["prompt"] = prompt
            return fallback

        with patch("hcm_agent.harness.synthesize_text", side_effect=fake_synthesize):
            result = harness.run(
                "According to the uploaded flexible work policy, how many remote work days can "
                "an employee request per week and when are they eligible?",
                session_id="s-focused-policy",
                employee_id="E001",
            )

        self.assertEqual(result.status, RunStatus.COMPLETED)
        self.assertIn("Question:", captured["prompt"])
        self.assertIn("Remote Work Eligibility", captured["prompt"])
        self.assertNotIn("Emergency Connectivity Support", captured["prompt"])
        self.assertEqual(len(result.citations), 1)
        self.assertNotIn("reimburses", result.message.lower())

    def test_sensitive_payroll_action_escalates_to_human_review(self):
        result = self.harness.run(
            "Raise a payroll query because my May payslip has a tax deduction issue",
            session_id="s-payroll",
            employee_id="E001",
        )

        self.assertEqual(result.operation, "payroll")
        self.assertEqual(result.status, RunStatus.ESCALATED)
        self.assertEqual(result.human_review.status, HumanReviewStatus.PENDING)
        self.assertIn("payroll", result.human_review.reason.lower())

    def test_onboarding_task_creation_recovers_after_transient_tool_failure(self):
        result = self.harness.run(
            "Create onboarding task for laptop setup for Priya joining June 20",
            session_id="s-onboarding",
            employee_id="HR001",
        )

        self.assertEqual(result.status, RunStatus.COMPLETED)
        self.assertEqual(result.operation, "onboarding")
        retry_steps = [s for s in result.trace if s.event == "tool_retry"]
        self.assertGreaterEqual(len(retry_steps), 1)

    def test_cost_budget_triggers_deterministic_escalation(self):
        harness = HCMHarness(registry=build_default_registry(), max_cost_usd=0.000001)
        result = harness.run(
            "Apply for 1 day leave starting June 15",
            session_id="s-cost",
            employee_id="E001",
        )

        self.assertEqual(result.status, RunStatus.ESCALATED)
        self.assertIn("cost", result.human_review.reason.lower())

    def test_completed_run_persists_cleared_slots(self):
        store = CopyingStore()
        harness = HCMHarness(
            registry=build_default_registry(),
            session_store=store,
            trace_recorder=TraceRecorder(log_dir=self.temp_dir.name),
        )

        result = harness.run(
            "Apply for 1 day leave starting June 15",
            session_id="s-store",
            employee_id="E001",
        )

        self.assertEqual(result.status, RunStatus.COMPLETED)
        self.assertEqual(store.saved_sessions["s-store"].slots, {})

    def test_leave_balance_completes_without_application_slots(self):
        result = self.harness.run("Check my leave balance", session_id="s-balance", employee_id="E001")

        self.assertEqual(result.status, RunStatus.COMPLETED)
        self.assertEqual(result.operation, "leave")
        self.assertEqual(result.tool_result["available_days"], 12)
        self.assertIn("available", result.message.lower())

    def test_onboarding_checklist_completes_without_task_creation_slots(self):
        result = self.harness.run(
            "Show onboarding checklist", session_id="s-checklist", employee_id="HR001"
        )

        self.assertEqual(result.status, RunStatus.COMPLETED)
        self.assertEqual(result.operation, "onboarding")
        self.assertIn("tasks", result.tool_result)
        self.assertIn("laptop setup", result.message.lower())

    def test_lowercase_onboarding_slots_are_normalized(self):
        result = self.harness.run(
            "create onboarding task for laptop setup for priya joining june 20",
            session_id="s-lower-onboarding",
            employee_id="HR001",
        )

        self.assertEqual(result.status, RunStatus.COMPLETED)
        self.assertEqual(result.operation, "onboarding")
        self.assertEqual(result.tool_result["candidate_name"], "Priya")
        self.assertEqual(result.tool_result["joining_date"], "2026-06-20")
        self.assertEqual(result.tool_result["task"], "laptop setup")

    def test_explicit_new_intent_overrides_previous_slot_followup(self):
        first = self.harness.run("Apply for leave", session_id="s-pivot", employee_id="E001")
        self.assertEqual(first.status, RunStatus.NEEDS_USER_INPUT)

        second = self.harness.run(
            "Actually fetch my June payslip", session_id="s-pivot", employee_id="E001"
        )

        self.assertEqual(second.operation, "payroll")

    def test_payroll_slot_followup_resumes_original_fetch_tool(self):
        first = self.harness.run("Fetch my payslip", session_id="s-payroll-fetch", employee_id="E001")
        self.assertEqual(first.status, RunStatus.NEEDS_USER_INPUT)
        self.assertIn("payroll month", first.message.lower())

        second = self.harness.run("april", session_id="s-payroll-fetch", employee_id="E001")

        self.assertEqual(second.status, RunStatus.COMPLETED)
        self.assertEqual(second.operation, "payroll")
        self.assertEqual(second.tool_result["month"], "April")
        self.assertEqual(second.tool_result["status"], "available")

    def test_policy_question_overrides_pending_payroll_slot_context(self):
        class StaticRetriever:
            def retrieve(self, *args, **kwargs):
                return [
                    Citation(
                        source="flexible_work_policy_2026.md#Emergency Connectivity Support:chunk-3-1",
                        title="Emergency Connectivity Support",
                        namespace="leave",
                        text=(
                            "If an employee loses home internet connectivity during an approved "
                            "remote work day, the company reimburses up to INR 1,500 per month "
                            "for temporary coworking space or mobile hotspot costs."
                        ),
                        score=0.71,
                        metadata={"filename": "flexible_work_policy_2026.md"},
                    )
                ]

        harness = HCMHarness(
            registry=build_default_registry(),
            retriever=StaticRetriever(),
            trace_recorder=TraceRecorder(log_dir=self.temp_dir.name),
        )
        first = harness.run("Fetch my payslip", session_id="s-policy-pivot", employee_id="E001")
        self.assertEqual(first.status, RunStatus.NEEDS_USER_INPUT)
        self.assertIn("payroll month", first.message.lower())

        with patch("hcm_agent.harness.synthesize_text", side_effect=lambda prompt, fallback, **_: fallback):
            second = harness.run(
                "What reimbursement is available if an employee loses home internet during "
                "an approved remote work day?",
                session_id="s-policy-pivot",
                employee_id="E001",
            )

        self.assertEqual(second.status, RunStatus.COMPLETED)
        self.assertEqual(second.operation, "policy_lookup")
        self.assertIn("INR 1,500", second.message)
        self.assertEqual(second.citations[0].title, "Emergency Connectivity Support")

    def test_step_budget_escalates_before_action_execution(self):
        harness = HCMHarness(
            registry=build_default_registry(),
            max_steps=1,
            trace_recorder=TraceRecorder(log_dir=self.temp_dir.name),
        )

        result = harness.run(
            "Apply for 1 day leave starting June 15", session_id="s-steps", employee_id="E001"
        )

        self.assertEqual(result.status, RunStatus.ESCALATED)
        self.assertIn("step", result.human_review.reason.lower())
        self.assertFalse(any(step.event == "tool_called" for step in result.trace))

    def test_step_budget_is_enforced_across_the_agent_loop(self):
        harness = HCMHarness(
            registry=build_default_registry(),
            max_steps=2,
            trace_recorder=TraceRecorder(log_dir=self.temp_dir.name),
        )

        result = harness.run(
            "Apply for 1 day leave starting June 15",
            session_id="s-loop-budget",
            employee_id="E001",
        )

        self.assertEqual(result.status, RunStatus.ESCALATED)
        self.assertIn("step", result.human_review.reason.lower())
        self.assertEqual(
            [step.event for step in result.trace],
            ["intent_classified", "operation_pack_loaded", "human_review_requested"],
        )
        self.assertFalse(any(step.event == "tool_called" for step in result.trace))

    def test_review_ids_are_unique_after_resolution(self):
        one = self.harness.run(
            "What is the policy on moon farming?",
            session_id="s-review",
            employee_id="E001",
        )
        first_id = one.metadata["review_id"]
        self.harness.resolve_human_review(first_id, HumanReviewStatus.REJECTED)

        two = self.harness.run(
            "What is the policy on Mars farming?",
            session_id="s-review",
            employee_id="E001",
        )
        second_id = two.metadata["review_id"]

        self.assertNotEqual(first_id, second_id)

    def test_operation_registry_accepts_new_pack_without_keyword_table_change(self):
        registry = build_default_registry()
        registry.packs["benefits"] = OperationPack(
            name="benefits",
            description="Benefits support",
            intent_examples=("benefits enrollment", "health insurance"),
            required_slots=(),
            allowed_tools=(),
            policy_namespaces=(),
            risk_level="medium",
        )

        pack = registry.classify("I need health insurance benefits enrollment help")

        self.assertEqual(pack.name, "benefits")


class CopyingStore:
    def __init__(self):
        self.sessions = {}
        self.saved_sessions = {}

    def get_session(self, session_id: str) -> SessionState:
        return self.sessions.setdefault(session_id, SessionState())

    def save_session(self, session_id: str, session: SessionState) -> None:
        self.sessions[session_id] = session
        self.saved_sessions[session_id] = deepcopy(session)

    def append_trace(self, session_id, trace):
        return None


if __name__ == "__main__":
    unittest.main()

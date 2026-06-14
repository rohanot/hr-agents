from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hcm_agent.gateway import gateway_status, synthesize_text
from hcm_agent.harness import HCMHarness
from hcm_agent.models import HumanReviewStatus, RunStatus
from hcm_agent.policies import EMBEDDING_DIMENSION, PolicyRetriever, build_default_policy_chunks, get_embedding
from hcm_agent.rag import DocumentIngestor, _is_valid_embedding_typmod
from hcm_agent.storage import InMemorySessionStore
from hcm_agent.memory import PreferenceMemory
from hcm_agent.evals import EvalCase, EvaluationRunner
from hcm_agent.observability import ObservabilityClient


class V2FeatureTests(unittest.TestCase):
    def test_langfuse_replaces_langsmith_in_gateway_status(self):
        old_langfuse = os.environ.get("LANGFUSE_PUBLIC_KEY")
        old_langfuse_secret = os.environ.get("LANGFUSE_SECRET_KEY")
        old_langsmith = os.environ.get("LANGSMITH_API_KEY")
        try:
            os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-test"
            os.environ["LANGFUSE_SECRET_KEY"] = "sk-test"
            os.environ["LANGSMITH_API_KEY"] = "legacy-ignored"
            status = gateway_status()
            self.assertTrue(status.langfuse_configured)
            self.assertFalse(hasattr(status, "langsmith_configured"))
        finally:
            if old_langfuse is None:
                os.environ.pop("LANGFUSE_PUBLIC_KEY", None)
            else:
                os.environ["LANGFUSE_PUBLIC_KEY"] = old_langfuse
            if old_langfuse_secret is None:
                os.environ.pop("LANGFUSE_SECRET_KEY", None)
            else:
                os.environ["LANGFUSE_SECRET_KEY"] = old_langfuse_secret
            if old_langsmith is None:
                os.environ.pop("LANGSMITH_API_KEY", None)
            else:
                os.environ["LANGSMITH_API_KEY"] = old_langsmith

    def test_synthesize_text_falls_back_to_groq_when_openrouter_fails(self):
        old_openrouter = os.environ.get("OPENROUTER_API_KEY")
        old_groq = os.environ.get("GROQ_API_KEY")
        old_reasoning = os.environ.get("HCM_REASONING_MODEL")
        old_router = os.environ.get("HCM_ROUTER_MODEL")

        class FakeLiteLLM:
            def __init__(self):
                self.models = []

            def completion(self, *, model, messages, temperature, max_tokens):
                self.models.append(model)
                if model.startswith("openrouter/"):
                    raise RuntimeError("insufficient credits")
                return {"choices": [{"message": {"content": "groq-ok"}}]}

        fake_litellm = FakeLiteLLM()
        try:
            os.environ["OPENROUTER_API_KEY"] = "or-test"
            os.environ["GROQ_API_KEY"] = "gsk-test"
            os.environ["HCM_REASONING_MODEL"] = "openrouter/openai/gpt-4o-mini"
            os.environ["HCM_ROUTER_MODEL"] = "groq/llama-3.1-8b-instant"

            with patch.dict("sys.modules", {"litellm": fake_litellm}):
                output = synthesize_text("hello", "fallback")

            self.assertEqual(output, "groq-ok")
            self.assertEqual(
                fake_litellm.models,
                ["openrouter/openai/gpt-4o-mini", "groq/llama-3.1-8b-instant"],
            )
        finally:
            if old_openrouter is None:
                os.environ.pop("OPENROUTER_API_KEY", None)
            else:
                os.environ["OPENROUTER_API_KEY"] = old_openrouter
            if old_groq is None:
                os.environ.pop("GROQ_API_KEY", None)
            else:
                os.environ["GROQ_API_KEY"] = old_groq
            if old_reasoning is None:
                os.environ.pop("HCM_REASONING_MODEL", None)
            else:
                os.environ["HCM_REASONING_MODEL"] = old_reasoning
            if old_router is None:
                os.environ.pop("HCM_ROUTER_MODEL", None)
            else:
                os.environ["HCM_ROUTER_MODEL"] = old_router

    def test_local_embedding_uses_bge_small_dimension(self):
        class FakeVector:
            def tolist(self):
                return [0.1] * EMBEDDING_DIMENSION

        class FakeModel:
            def __init__(self):
                self.calls = []

            def embed(self, texts):
                self.calls.append(list(texts))
                return iter([FakeVector()])

        fake_model = FakeModel()
        with patch("hcm_agent.policies._load_local_embedding_model", return_value=fake_model):
            embedding = get_embedding("annual leave policy")

        self.assertEqual(len(embedding), EMBEDDING_DIMENSION)
        self.assertEqual(EMBEDDING_DIMENSION, 384)
        self.assertEqual(fake_model.calls, [["annual leave policy"]])

    def test_embedding_failure_requires_explicit_hash_fallback(self):
        old_allow_fallback = os.environ.get("HCM_ALLOW_EMBEDDING_FALLBACK")
        try:
            os.environ.pop("HCM_ALLOW_EMBEDDING_FALLBACK", None)
            with patch("hcm_agent.policies._load_local_embedding_model", side_effect=RuntimeError("model missing")):
                with self.assertRaises(RuntimeError):
                    get_embedding("annual leave policy")

            os.environ["HCM_ALLOW_EMBEDDING_FALLBACK"] = "true"
            with patch("hcm_agent.policies._load_local_embedding_model", side_effect=RuntimeError("model missing")):
                embedding = get_embedding("annual leave policy")

            self.assertEqual(len(embedding), EMBEDDING_DIMENSION)
        finally:
            if old_allow_fallback is None:
                os.environ.pop("HCM_ALLOW_EMBEDDING_FALLBACK", None)
            else:
                os.environ["HCM_ALLOW_EMBEDDING_FALLBACK"] = old_allow_fallback

    def test_pgvector_384_typmod_is_treated_as_valid_schema(self):
        self.assertTrue(_is_valid_embedding_typmod(384))
        self.assertTrue(_is_valid_embedding_typmod(-1))
        self.assertFalse(_is_valid_embedding_typmod(1536))

    def test_document_ingestor_preserves_metadata_and_chunks_markdown(self):
        ingestor = DocumentIngestor()
        content = (
            "# Leave Policy\n\n"
            "Employees receive annual leave and manager approval rules.\n\n"
            "## Payroll Policy\n\n"
            "Payslips are available after monthly payroll closure."
        ).encode("utf-8")
        with patch("hcm_agent.rag.get_embedding", return_value=[0.0] * EMBEDDING_DIMENSION):
            result = ingestor.ingest_bytes(
                content,
                filename="handbook.md",
                namespace="leave",
                tags=["demo", "policy"],
                uploaded_by="tester",
            )

        self.assertEqual(result.filename, "handbook.md")
        self.assertGreaterEqual(len(result.chunks), 2)
        first = result.chunks[0]
        self.assertEqual(first.namespace, "leave")
        self.assertEqual(first.metadata["filename"], "handbook.md")
        self.assertEqual(first.metadata["tags"], ["demo", "policy"])
        self.assertIn("Leave", first.title)
        self.assertEqual(len(first.embedding), 384)

    def test_in_memory_human_review_can_resume_with_edited_payload(self):
        store = InMemorySessionStore()
        harness = HCMHarness(session_store=store)

        result = harness.run(
            "Raise a payroll query because my May payslip tax deduction is wrong",
            session_id="resume-demo",
            employee_id="E001",
        )
        self.assertEqual(result.status, RunStatus.ESCALATED)
        review_id = result.metadata["review_id"]

        resumed = harness.resume_human_review(
            review_id,
            HumanReviewStatus.APPROVED,
            reviewer_notes="Approved after payroll review.",
            edited_payload={"month": "June"},
        )

        self.assertIsNotNone(resumed)
        self.assertEqual(resumed.status, RunStatus.COMPLETED)
        self.assertEqual(resumed.tool_result["ticket_id"], "PAY-E001-JUNE")
        self.assertEqual(store.get_review(review_id).status, HumanReviewStatus.APPROVED)

    def test_policy_retriever_metadata_filter_limits_lexical_results(self):
        ingestor = DocumentIngestor()
        with patch("hcm_agent.rag.get_embedding", return_value=[0.0] * EMBEDDING_DIMENSION):
            alpha = ingestor.ingest_bytes(
                b"# Alpha Leave\nAnnual leave applies to employees.",
                filename="alpha.md",
                namespace="leave",
                tags=["alpha"],
                uploaded_by="tester",
            ).chunks
            beta = ingestor.ingest_bytes(
                b"# Beta Leave\nAnnual leave requires special approval.",
                filename="beta.md",
                namespace="leave",
                tags=["beta"],
                uploaded_by="tester",
            ).chunks
        retriever = PolicyRetriever(chunks=[*alpha, *beta])

        results = retriever.retrieve(
            "annual leave approval",
            ("leave",),
            metadata_filter={"tags": ["beta"]},
        )

        self.assertTrue(results)
        self.assertTrue(all("beta.md" in item.source for item in results))

    def test_policy_retriever_prioritizes_exact_uploaded_policy_over_seed_policy(self):
        ingestor = DocumentIngestor()
        with patch("hcm_agent.rag.get_embedding", return_value=[0.0] * EMBEDDING_DIMENSION):
            uploaded = ingestor.ingest_bytes(
                (
                    b"# Uploaded Emergency Leave Policy\n\n"
                    b"## Emergency Leave\n"
                    b"Employees can take 3 days of emergency leave with manager notification."
                ),
                filename="uploaded_emergency_leave.md",
                namespace="leave",
                tags=["uploaded"],
                uploaded_by="tester",
            ).chunks
        retriever = PolicyRetriever(chunks=[*build_default_policy_chunks(), *uploaded])

        results = retriever.retrieve(
            "What is the emergency leave policy from the uploaded emergency leave document?",
            ("leave",),
            limit=3,
        )

        self.assertTrue(results)
        self.assertIn("uploaded_emergency_leave.md", results[0].source)
        self.assertIn("3 days", results[0].text)
        self.assertTrue(all("built-in-policy" not in item.metadata.get("filename", "") for item in results))

    def test_db_retriever_keeps_uploaded_chunk_when_sql_scores_are_weak(self):
        row = (
            "leave",
            "Emergency Leave",
            "uploaded_emergency_leave.md#Emergency Leave:chunk-1-1",
            "Employees can take 3 days of emergency leave with manager notification.",
            {"filename": "uploaded_emergency_leave.md", "tags": ["uploaded"]},
            0.016,
            0.0,
        )

        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, *args, **kwargs):
                return None

            def fetchall(self):
                return [row]

        class FakeConnection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def cursor(self):
                return FakeCursor()

        fake_psycopg = SimpleNamespace(connect=lambda _: FakeConnection())
        retriever = PolicyRetriever(database_url="postgresql://fake")

        with patch.dict("sys.modules", {"psycopg": fake_psycopg}), patch(
            "hcm_agent.policies.get_embedding", return_value=[0.0] * EMBEDDING_DIMENSION
        ):
            results = retriever._retrieve_db(
                "What is the emergency leave policy from the uploaded emergency leave document?",
                ("leave",),
                limit=1,
            )

        self.assertTrue(results)
        self.assertIn("uploaded_emergency_leave.md", results[0].source)
        self.assertIn("3 days", results[0].text)

    def test_mem0_preference_memory_only_stores_explicit_preferences(self):
        memory = PreferenceMemory(client=None, enabled=True)

        stored = memory.maybe_store_preference(
            "E001",
            "Please remember that I prefer concise leave explanations.",
        )
        skipped = memory.maybe_store_preference(
            "E001",
            "My May payslip tax deduction is wrong and ticket PAY-E001-MAY should be fixed.",
        )

        self.assertTrue(stored)
        self.assertFalse(skipped)
        self.assertEqual(len(memory.local_preferences["E001"]), 1)

    def test_eval_runner_emits_scores_to_observability_client(self):
        class FakeObservability:
            def __init__(self):
                self.scores = []

            def emit_eval_score(self, **kwargs):
                self.scores.append(kwargs)

            def emit_trace(self, **kwargs):
                return None

        observability = FakeObservability()
        harness = HCMHarness(observability=observability)
        report = EvaluationRunner(harness).run(
            [
                EvalCase(
                    name="policy",
                    message="What is our maternity leave policy?",
                    expected_operation="policy_lookup",
                    expected_status=RunStatus.COMPLETED,
                    requires_citation=True,
                )
            ]
        )

        self.assertEqual(report.failed, 0)
        score_names = {score["name"] for score in observability.scores}
        self.assertIn("routing_accuracy", score_names)
        self.assertIn("grounding_pass_rate", score_names)

    def test_langfuse_observability_uses_base_url_and_v4_score_api(self):
        old_values = {
            name: os.environ.get(name)
            for name in (
                "LANGFUSE_PUBLIC_KEY",
                "LANGFUSE_SECRET_KEY",
                "LANGFUSE_HOST",
                "LANGFUSE_BASE_URL",
            )
        }

        class FakeLangfuse:
            instances = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.scores = []
                FakeLangfuse.instances.append(self)

            def create_score(self, **kwargs):
                self.scores.append(kwargs)

            def flush(self):
                return None

        try:
            os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-test"
            os.environ["LANGFUSE_SECRET_KEY"] = "sk-test"
            os.environ.pop("LANGFUSE_HOST", None)
            os.environ["LANGFUSE_BASE_URL"] = "https://cloud.langfuse.com"

            with patch.dict("sys.modules", {"langfuse": SimpleNamespace(Langfuse=FakeLangfuse)}):
                client = ObservabilityClient()
                exported = client.emit_eval_score(
                    session_id="offline-eval-suite",
                    name="routing_accuracy",
                    value=1.0,
                    metadata={"total": 1},
                )

            self.assertTrue(exported)
            self.assertEqual(client.mode, "langfuse_active")
            self.assertEqual(FakeLangfuse.instances[0].kwargs["host"], "https://cloud.langfuse.com")
            self.assertEqual(FakeLangfuse.instances[0].scores[0]["session_id"], "offline-eval-suite")
            self.assertNotIn("trace_id", FakeLangfuse.instances[0].scores[0])
            self.assertEqual(client.score_exports, 1)
        finally:
            for name, value in old_values.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


if __name__ == "__main__":
    unittest.main()

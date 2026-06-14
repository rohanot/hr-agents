import unittest

from hcm_agent.evals import EvaluationRunner, build_default_eval_cases
from hcm_agent.harness import HCMHarness
from hcm_agent.operations.registry import build_default_registry


class EvaluationRunnerTests(unittest.TestCase):
    def test_default_eval_suite_measures_core_assignment_behaviors(self):
        harness = HCMHarness(registry=build_default_registry())
        report = EvaluationRunner(harness).run(build_default_eval_cases())

        self.assertGreaterEqual(report.total, 8)
        self.assertEqual(report.failed, 0)
        self.assertIn("routing_accuracy", report.metrics)
        self.assertIn("grounding_pass_rate", report.metrics)
        self.assertIn("tool_success_rate", report.metrics)
        self.assertIn("hitl_trigger_rate", report.metrics)


if __name__ == "__main__":
    unittest.main()

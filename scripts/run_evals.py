from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from hcm_agent.evals import EvaluationRunner, build_default_eval_cases
from hcm_agent.harness import HCMHarness
from hcm_agent.operations.registry import build_default_registry


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env.local")
    harness = HCMHarness(registry=build_default_registry())
    report = EvaluationRunner(harness).run(build_default_eval_cases())
    observability = harness.observability
    payload = {
        **asdict(report),
        "observability": {
            "mode": observability.mode,
            "langfuse_score_exports": observability.score_exports,
            "langfuse_score_export_errors": observability.score_export_errors,
            "note": (
                "Langfuse scores were exported."
                if observability.score_exports
                else "Langfuse score export skipped; check keys, host, package, or network."
            ),
        },
    }
    print(json.dumps(payload, indent=2))
    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

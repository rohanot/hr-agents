# Operation Pack Template

Use this template to add a new HR operation.

```python
OperationPack(
    name="benefits",
    description="Benefits eligibility and enrollment support.",
    intent_examples=(
        "enroll in health insurance",
        "benefits eligibility",
        "dependent coverage",
    ),
    required_slots=("benefit_type",),
    allowed_tools=("check_benefits_eligibility", "create_benefits_ticket"),
    policy_namespaces=("benefits",),
    risk_level="medium",
    eval_cases=("Can I add my spouse to health insurance?",),
)
```

Add:

- policy chunks under the matching namespace
- tool implementation in `MockHRISTools` or a real adapter
- schema docs for the tool payload
- offline eval cases covering happy path, missing slots, and escalation


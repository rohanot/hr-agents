from __future__ import annotations

import os
from dataclasses import dataclass, field


SENSITIVE_TERMS = {
    "payslip",
    "payroll",
    "salary",
    "deduction",
    "tax",
    "ticket",
    "leave_application_id",
    "policy",
    "approval",
}


@dataclass
class PreferenceMemory:
    client: object | None = None
    enabled: bool = False
    local_preferences: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "PreferenceMemory":
        if not os.getenv("MEM0_API_KEY"):
            return cls(enabled=False)
        try:
            from mem0 import MemoryClient

            return cls(client=MemoryClient(api_key=os.getenv("MEM0_API_KEY")), enabled=True)
        except Exception:
            return cls(enabled=False)

    def search(self, user_id: str, query: str) -> list[str]:
        if not self.enabled:
            return []
        if self.client is None:
            return self.local_preferences.get(user_id, [])
        try:
            results = self.client.search(query=query, user_id=user_id)
            return [str(item.get("memory", item)) for item in results]
        except Exception:
            return []

    def maybe_store_preference(self, user_id: str, message: str) -> bool:
        if not self.enabled or not _looks_like_preference(message) or _looks_sensitive(message):
            return False
        preference = message.strip()
        if self.client is None:
            self.local_preferences.setdefault(user_id, []).append(preference)
            return True
        try:
            self.client.add(preference, user_id=user_id)
            return True
        except Exception:
            return False


def _looks_like_preference(message: str) -> bool:
    lowered = message.lower()
    return "remember" in lowered and ("prefer" in lowered or "preference" in lowered or "like" in lowered)


def _looks_sensitive(message: str) -> bool:
    lowered = message.lower()
    return any(term in lowered for term in SENSITIVE_TERMS)

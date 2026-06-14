from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SessionState:
    operation: str | None = None
    slots: dict[str, Any] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)

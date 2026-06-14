from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request


BASE_URL = "http://localhost:8000"


def get(path: str):
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def post(path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for_api() -> None:
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            if get("/health")["status"] == "ok":
                return
        except Exception:
            time.sleep(2)
    raise RuntimeError("API did not become healthy within 60 seconds")


def main() -> int:
    wait_for_api()
    health = get("/health")
    operations = get("/api/operations")
    chat = post(
        "/api/chat",
        {
            "message": "Apply for 2 days leave starting June 15",
            "session_id": "smoke-session",
            "employee_id": "E001",
        },
    )
    checks = [
        health["status"] == "ok",
        len(operations) >= 4,
        chat["status"] == "completed",
        chat["operation"] == "leave",
        bool(chat["citations"]),
        bool(chat["trace"]),
    ]
    result = {
        "health": health["status"],
        "operation_count": len(operations),
        "chat_status": chat["status"],
        "chat_operation": chat["operation"],
        "citation_count": len(chat["citations"]),
        "trace_steps": len(chat["trace"]),
        "passed": all(checks),
    }
    print(json.dumps(result, indent=2))
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())

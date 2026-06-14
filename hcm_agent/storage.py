from __future__ import annotations

import json
from dataclasses import asdict
from typing import Protocol

from hcm_agent.harness_types import SessionState
from hcm_agent.models import Citation, HumanReviewRecord, HumanReviewStatus, TraceStep


class SessionStore(Protocol):
    def get_session(self, session_id: str) -> SessionState: ...

    def save_session(self, session_id: str, session: SessionState) -> None: ...

    def append_trace(self, session_id: str, trace: list[TraceStep]) -> None: ...

    def create_review(self, record: HumanReviewRecord) -> None: ...

    def list_reviews(self, status: HumanReviewStatus | None = None) -> list[HumanReviewRecord]: ...

    def get_review(self, review_id: str) -> HumanReviewRecord | None: ...

    def update_review(
        self,
        review_id: str,
        status: HumanReviewStatus,
        *,
        reviewer_notes: str = "",
        resume_payload: dict | None = None,
    ) -> HumanReviewRecord | None: ...


class InMemorySessionStore:
    def __init__(self):
        self.sessions: dict[str, SessionState] = {}
        self.traces: dict[str, list[TraceStep]] = {}
        self.reviews: dict[str, HumanReviewRecord] = {}

    def get_session(self, session_id: str) -> SessionState:
        return self.sessions.setdefault(session_id, SessionState())

    def save_session(self, session_id: str, session: SessionState) -> None:
        self.sessions[session_id] = session

    def append_trace(self, session_id: str, trace: list[TraceStep]) -> None:
        self.traces.setdefault(session_id, []).extend(trace)

    def create_review(self, record: HumanReviewRecord) -> None:
        self.reviews[record.review_id] = record

    def list_reviews(self, status: HumanReviewStatus | None = None) -> list[HumanReviewRecord]:
        reviews = list(self.reviews.values())
        if status is not None:
            reviews = [review for review in reviews if review.status == status]
        return reviews

    def get_review(self, review_id: str) -> HumanReviewRecord | None:
        return self.reviews.get(review_id)

    def update_review(
        self,
        review_id: str,
        status: HumanReviewStatus,
        *,
        reviewer_notes: str = "",
        resume_payload: dict | None = None,
    ) -> HumanReviewRecord | None:
        record = self.reviews.get(review_id)
        if not record:
            return None
        record.status = status
        record.reviewer_notes = reviewer_notes
        record.resume_payload = resume_payload or {}
        return record


class PostgresSessionStore:
    def __init__(self, database_url: str):
        self.database_url = database_url
        self._ensure_schema()

    def get_session(self, session_id: str) -> SessionState:
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT operation, slots, messages FROM agent_sessions WHERE session_id = %s",
                    (session_id,),
                )
                row = cur.fetchone()
        if not row:
            return SessionState()
        operation, slots, messages = row
        return SessionState(operation=operation, slots=slots or {}, messages=messages or [])

    def save_session(self, session_id: str, session: SessionState) -> None:
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO agent_sessions (session_id, operation, slots, messages)
                    VALUES (%s, %s, %s::jsonb, %s::jsonb)
                    ON CONFLICT (session_id)
                    DO UPDATE SET operation = EXCLUDED.operation,
                                  slots = EXCLUDED.slots,
                                  messages = EXCLUDED.messages,
                                  updated_at = NOW()
                    """,
                    (
                        session_id,
                        session.operation,
                        json.dumps(session.slots),
                        json.dumps(session.messages),
                    ),
                )
                conn.commit()

    def append_trace(self, session_id: str, trace: list[TraceStep]) -> None:
        if not trace:
            return
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                for step in trace:
                    cur.execute(
                        """
                        INSERT INTO agent_traces (session_id, event, agent, tool_name, payload)
                        VALUES (%s, %s, %s, %s, %s::jsonb)
                        """,
                        (
                            session_id,
                            step.event,
                            step.agent,
                            step.tool_name,
                            json.dumps(asdict(step), default=str),
                        ),
                    )
                conn.commit()

    def create_review(self, record: HumanReviewRecord) -> None:
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO human_reviews (
                        review_id, status, session_id, employee_id, operation, reason,
                        payload, trace, citations, cost_usd, reviewer_notes, resume_payload
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s::jsonb)
                    ON CONFLICT (review_id)
                    DO UPDATE SET status = EXCLUDED.status,
                                  payload = EXCLUDED.payload,
                                  trace = EXCLUDED.trace,
                                  citations = EXCLUDED.citations,
                                  updated_at = NOW()
                    """,
                    (
                        record.review_id,
                        record.status.value,
                        record.session_id,
                        record.employee_id,
                        record.operation,
                        record.reason,
                        json.dumps(record.payload, default=str),
                        json.dumps([asdict(step) for step in record.trace], default=str),
                        json.dumps([asdict(citation) for citation in record.citations], default=str),
                        record.cost_usd,
                        record.reviewer_notes,
                        json.dumps(record.resume_payload, default=str),
                    ),
                )
                conn.commit()

    def list_reviews(self, status: HumanReviewStatus | None = None) -> list[HumanReviewRecord]:
        import psycopg

        query = """
            SELECT review_id, status, session_id, employee_id, operation, reason,
                   payload, trace, citations, cost_usd, reviewer_notes, resume_payload
            FROM human_reviews
        """
        params: tuple = ()
        if status is not None:
            query += " WHERE status = %s"
            params = (status.value,)
        query += " ORDER BY created_at DESC"

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                rows = cur.fetchall()
        return [_review_from_row(row) for row in rows]

    def get_review(self, review_id: str) -> HumanReviewRecord | None:
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT review_id, status, session_id, employee_id, operation, reason,
                           payload, trace, citations, cost_usd, reviewer_notes, resume_payload
                    FROM human_reviews
                    WHERE review_id = %s
                    """,
                    (review_id,),
                )
                row = cur.fetchone()
        return _review_from_row(row) if row else None

    def update_review(
        self,
        review_id: str,
        status: HumanReviewStatus,
        *,
        reviewer_notes: str = "",
        resume_payload: dict | None = None,
    ) -> HumanReviewRecord | None:
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE human_reviews
                    SET status = %s,
                        reviewer_notes = %s,
                        resume_payload = %s::jsonb,
                        updated_at = NOW()
                    WHERE review_id = %s
                    RETURNING review_id, status, session_id, employee_id, operation, reason,
                              payload, trace, citations, cost_usd, reviewer_notes, resume_payload
                    """,
                    (
                        status.value,
                        reviewer_notes,
                        json.dumps(resume_payload or {}, default=str),
                        review_id,
                    ),
                )
                row = cur.fetchone()
                conn.commit()
        return _review_from_row(row) if row else None

    def _ensure_schema(self) -> None:
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS human_reviews (
                      review_id TEXT PRIMARY KEY,
                      status TEXT NOT NULL,
                      session_id TEXT NOT NULL,
                      employee_id TEXT NOT NULL,
                      operation TEXT NOT NULL,
                      reason TEXT NOT NULL,
                      payload JSONB NOT NULL DEFAULT '{}',
                      trace JSONB NOT NULL DEFAULT '[]',
                      citations JSONB NOT NULL DEFAULT '[]',
                      cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0,
                      reviewer_notes TEXT NOT NULL DEFAULT '',
                      resume_payload JSONB NOT NULL DEFAULT '{}',
                      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                      updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS human_reviews_status_idx ON human_reviews (status, created_at DESC);"
                )
                conn.commit()


def _review_from_row(row) -> HumanReviewRecord:
    (
        review_id,
        status,
        session_id,
        employee_id,
        operation,
        reason,
        payload,
        trace,
        citations,
        cost_usd,
        reviewer_notes,
        resume_payload,
    ) = row
    return HumanReviewRecord(
        review_id=review_id,
        status=HumanReviewStatus(status),
        session_id=session_id,
        employee_id=employee_id,
        operation=operation,
        reason=reason,
        payload=payload or {},
        trace=[TraceStep(**item) for item in (trace or [])],
        citations=[Citation(**item) for item in (citations or [])],
        cost_usd=float(cost_usd or 0.0),
        reviewer_notes=reviewer_notes or "",
        resume_payload=resume_payload or {},
    )

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from hcm_agent.contracts import DocumentUploadInput, HumanReviewDecisionInput
from hcm_agent.gateway import gateway_status
from hcm_agent.harness import HCMHarness
from hcm_agent.models import HumanReviewStatus
from hcm_agent.operations.registry import build_default_registry
from hcm_agent.policies import PolicyRetriever
from hcm_agent.rag import DocumentIngestor, PostgresDocumentStore
from hcm_agent.storage import PostgresSessionStore


def build_harness() -> HCMHarness:
    database_url = os.getenv("DATABASE_URL")
    store = PostgresSessionStore(database_url) if database_url else None
    retriever = PolicyRetriever(database_url=database_url)
    return HCMHarness(
        registry=build_default_registry(),
        session_store=store,
        retriever=retriever,
    )



app = FastAPI(
    title="Darwinbox Agentic HCM Workflow Engine",
    version="0.1.0",
    description="Lean agent harness for expandable HR operations with RAG, tools, HITL, evals, and traces.",
)
harness = build_harness()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = "operator-session"
    employee_id: str = "E001"


class ReviewDecision(BaseModel):
    status: HumanReviewStatus
    reviewer_notes: str = ""
    edited_payload: dict[str, Any] = Field(default_factory=dict)


@app.get("/health")
def health() -> dict[str, Any]:
    status = gateway_status()
    return {
        "status": "ok",
        "service": "darwinbox-hcm-agent",
        "primary_provider": status.primary_provider,
        "langfuse_primary_plane": True,
        "langfuse_configured": status.langfuse_configured,
        "langfuse_mode": "active" if status.langfuse_configured else "ready_local_fallback_active",
        "local_trace_fallback": True,
        "mem0_configured": status.mem0_configured,
        "routes": [asdict(route) for route in status.routes],
    }


@app.get("/api/operations")
def operations() -> list[dict[str, Any]]:
    return [asdict(pack) for pack in harness.registry.all()]


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    result = harness.run(
        request.message,
        session_id=request.session_id,
        employee_id=request.employee_id,
    )
    return _result_to_dict(result)


@app.get("/api/sessions/{session_id}/trace")
def session_trace(session_id: str) -> list[dict[str, Any]]:
    path = Path("logs/traces") / f"{session_id}.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            import json

            rows.append(json.loads(line))
    return rows


@app.get("/api/human-reviews")
def human_reviews() -> list[dict[str, Any]]:
    return [_result_to_dict(result) for result in harness.list_human_reviews()]


@app.post("/api/human-reviews/{review_id}")
def resolve_review(review_id: str, decision: ReviewDecision) -> dict[str, Any]:
    result = harness.resume_human_review(
        review_id,
        decision.status,
        reviewer_notes=decision.reviewer_notes,
        edited_payload=decision.edited_payload,
    )
    if not result:
        raise HTTPException(status_code=404, detail="Review not found")
    return _result_to_dict(result)


@app.post("/api/rag/documents")
async def upload_document(
    file: UploadFile = File(...),
    namespace: str = Form("general"),
    tags: str = Form(""),
    uploaded_by: str = Form("hr-operator"),
) -> dict[str, Any]:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL is required for persisted document upload")
    data = await file.read()
    tag_list = [item.strip() for item in tags.split(",") if item.strip()]
    upload = DocumentUploadInput(
        filename=file.filename or "uploaded-document",
        namespace=namespace,
        tags=tag_list,
        uploaded_by=uploaded_by,
    )
    document = DocumentIngestor().ingest_bytes(
        data,
        filename=upload.filename,
        namespace=upload.namespace,
        tags=upload.tags,
        uploaded_by=upload.uploaded_by,
    )
    PostgresDocumentStore(database_url).upsert_document(document)
    return {
        "document_id": document.document_id,
        "filename": document.filename,
        "namespace": document.namespace,
        "chunk_count": len(document.chunks),
        "metadata": document.metadata,
    }


@app.get("/api/rag/documents")
def list_documents() -> list[dict[str, Any]]:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return []
    return PostgresDocumentStore(database_url).list_documents()


@app.delete("/api/rag/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, Any]:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL is required for persisted document deletion")
    deleted = PostgresDocumentStore(database_url).delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "document_id": document_id}


def _result_to_dict(result) -> dict[str, Any]:
    data = asdict(result)
    data["status"] = result.status.value
    data["human_review"]["status"] = result.human_review.status.value
    return data

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from uuid import uuid4

import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


st.set_page_config(page_title="Darwinbox HCM Agent", layout="wide")
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; max-width: 1320px; }
    .hero {
      border: 1px solid #d8e2ef;
      border-radius: 10px;
      padding: 1rem 1.1rem;
      background: linear-gradient(135deg, #f8fbff 0%, #eef5ff 100%);
      margin-bottom: 1rem;
    }
    .metric-card {
      border: 1px solid #d8e2ef;
      border-radius: 8px;
      padding: .75rem;
      background: #ffffff;
    }
    .status-ok { color: #126b3f; font-weight: 700; }
    .status-warn { color: #8a5a00; font-weight: 700; }
    .small-muted { color: #65758b; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str):
    with urllib.request.urlopen(f"{API_BASE_URL}{path}", timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def api_delete(path: str):
    req = urllib.request.Request(f"{API_BASE_URL}{path}", method="DELETE")
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def api_post(path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{API_BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as response:
        return json.loads(response.read().decode("utf-8"))


def api_upload(path: str, file_name: str, file_bytes: bytes, fields: dict[str, str]):
    boundary = f"----darwinbox-{uuid4().hex}"
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(str(value).encode("utf-8"))
        body.extend(b"\r\n")
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        (
            f'Content-Disposition: form-data; name="file"; filename="{file_name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
    )
    body.extend(file_bytes)
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        f"{API_BASE_URL}{path}",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.loads(response.read().decode("utf-8"))


def friendly_api_error(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            detail = json.loads(exc.read().decode("utf-8")).get("detail")
        except Exception:
            detail = exc.reason
        return f"API returned {exc.code}: {detail}"
    return f"API unavailable. Start it with `docker compose up --build`. Details: {exc}"


if "session_id" not in st.session_state:
    st.session_state.session_id = "operator-session"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None


st.markdown(
    """
    <div class="hero">
      <h2 style="margin:0">Darwinbox Agentic HCM Workflow Engine</h2>
      <div class="small-muted">Production-MVP harness: bounded agent loop, grounded RAG, typed tools, persisted HITL resume, Langfuse traces, and eval gates.</div>
    </div>
    """,
    unsafe_allow_html=True,
)


try:
    health = api_get("/health")
except Exception as exc:
    health = None
    st.error(friendly_api_error(exc))


if health:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("API", health["status"])
    c2.metric("Provider", health["primary_provider"])
    c3.metric("Langfuse", "active" if health["langfuse_configured"] else "local fallback")
    c4.metric("Mem0", "configured" if health.get("mem0_configured") else "off")


tab_chat, tab_upload, tab_hitl, tab_evals, tab_ops = st.tabs(
    ["Chat", "Knowledge Upload", "Human Review", "Evaluations", "Operations"]
)


with tab_chat:
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Agent Conversation")
        st.text_input("Session ID", key="session_id")
        employee_id = st.text_input("Employee ID", value="E001")
        examples = [
            "Apply for 3 days leave starting June 15",
            "What is our maternity leave policy?",
            "Raise a payroll query because my May payslip has a tax deduction issue",
            "Create onboarding task for laptop setup for Priya joining June 20",
            "Please remember that I prefer concise leave explanations.",
        ]
        cols = st.columns(2)
        selected = cols[0].selectbox("Scenario", [""] + examples)
        if cols[1].button("Reset session"):
            st.session_state.messages = []
            st.session_state.last_result = None
            st.rerun()
        prompt = st.chat_input("Ask an HR operations question")
        if selected and st.button("Run scenario"):
            prompt = selected

        for item in st.session_state.messages:
            with st.chat_message(item["role"]):
                st.write(item["content"])

        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)
            try:
                result = api_post(
                    "/api/chat",
                    {"message": prompt, "session_id": st.session_state.session_id, "employee_id": employee_id},
                )
                st.session_state.last_result = result
                st.session_state.messages.append({"role": "assistant", "content": result["message"]})
                with st.chat_message("assistant"):
                    st.write(result["message"])
                    if result.get("citations"):
                        st.markdown("**Citations**")
                        for citation in result["citations"]:
                            st.caption(f"{citation['source']} | score={citation['score']}")
            except Exception as exc:
                st.error(friendly_api_error(exc))

    with right:
        st.subheader("Run Snapshot")
        result = st.session_state.last_result
        if result:
            st.metric("Status", result["status"])
            st.metric("Operation", result["operation"])
            st.metric("Cost estimate", f"${result.get('cost_usd', 0):.6f}")
            st.metric("Citations", len(result.get("citations", [])))
            if result.get("metadata", {}).get("review_id"):
                st.info(f"Review ID: {result['metadata']['review_id']}")
        else:
            st.info("Run a scenario to see status, cost, citations, and HITL state.")

        st.subheader("Live Trace")
        try:
            trace = api_get(f"/api/sessions/{st.session_state.session_id}/trace")
            for step in trace[-10:]:
                label = f"{step['agent']} - {step['event']} - {step.get('tool_name') or 'no tool'}"
                with st.expander(label):
                    st.json(step)
            if not trace:
                st.caption("Trace appears after the first run.")
        except Exception as exc:
            st.warning(friendly_api_error(exc))


with tab_upload:
    st.subheader("Upload Policy Knowledge")
    st.caption("PDF, DOCX, TXT, and Markdown are extracted, structure-chunked, embedded with local BGE-small vectors, and stored with metadata.")
    uploaded = st.file_uploader("Policy file", type=["pdf", "docx", "txt", "md", "markdown"])
    col_a, col_b, col_c = st.columns(3)
    namespace = col_a.selectbox("Namespace", ["leave", "payroll", "onboarding", "policy_lookup", "general"])
    tags = col_b.text_input("Tags", value="policy")
    uploaded_by = col_c.text_input("Uploaded by", value="hr-operator")
    if uploaded and st.button("Index document"):
        try:
            response = api_upload(
                "/api/rag/documents",
                uploaded.name,
                uploaded.getvalue(),
                {"namespace": namespace, "tags": tags, "uploaded_by": uploaded_by},
            )
            st.success(f"Indexed {response['chunk_count']} chunk(s) from {response['filename']}.")
            st.json(response)
        except Exception as exc:
            st.error(friendly_api_error(exc))

    st.markdown("### Indexed Documents")
    try:
        docs = api_get("/api/rag/documents")
        if not docs:
            st.info("No uploaded documents yet. Seeded policy chunks are still available.")
        for doc in docs:
            cols = st.columns([3, 1, 1])
            cols[0].write(f"**{doc['filename']}**  \n`{doc['document_id']}`")
            cols[1].write(f"{doc['namespace']}  \n{doc['chunk_count']} chunks")
            if cols[2].button("Delete", key=f"delete-{doc['document_id']}"):
                api_delete(f"/api/rag/documents/{urllib.parse.quote(doc['document_id'])}")
                st.rerun()
    except Exception as exc:
        st.warning(friendly_api_error(exc))


with tab_hitl:
    st.subheader("Human Review Queue")
    st.caption("Sensitive or uncertain operations pause here. Reviewers can approve, reject, or edit the pending tool payload and resume execution.")
    try:
        reviews = api_get("/api/human-reviews")
        if not reviews:
            st.success("No pending human reviews.")
        for review in reviews:
            review_id = review.get("metadata", {}).get("review_id", "unknown")
            with st.expander(f"{review_id} - {review['operation']}", expanded=True):
                st.write(review["human_review"]["reason"])
                st.json(review["human_review"]["payload"])
                notes = st.text_area("Reviewer notes", key=f"notes-{review_id}", value="")
                edit_text = st.text_area(
                    "Edited payload JSON",
                    key=f"edit-{review_id}",
                    value=json.dumps(review["human_review"]["payload"].get("payload", {}), indent=2),
                )
                cols = st.columns(3)
                if cols[0].button("Approve and resume", key=f"approve-{review_id}"):
                    api_post(
                        f"/api/human-reviews/{review_id}",
                        {
                            "status": "approved",
                            "reviewer_notes": notes,
                            "edited_payload": json.loads(edit_text or "{}"),
                        },
                    )
                    st.rerun()
                if cols[1].button("Reject", key=f"reject-{review_id}"):
                    api_post(
                        f"/api/human-reviews/{review_id}",
                        {"status": "rejected", "reviewer_notes": notes, "edited_payload": {}},
                    )
                    st.rerun()
                if cols[2].button("Refresh", key=f"refresh-{review_id}"):
                    st.rerun()
    except Exception as exc:
        st.warning(friendly_api_error(exc))


with tab_evals:
    st.subheader("Evaluation Gates")
    st.write("Run these before changing prompts/tools and after release to monitor drift.")
    st.code("python -m pytest -q\npython scripts/run_evals.py\npromptfoo eval -c promptfooconfig.yaml", language="bash")
    st.markdown(
        """
        **Coverage shown in this MVP**
        - Routing, slot filling, retries, fallbacks, HITL, and RAG grounding via pytest.
        - Offline behavior checks via `scripts/run_evals.py`.
        - Prompt injection, grounding, tool misuse, and safety scenarios via Promptfoo.
        - Langfuse score export is reported by `scripts/run_evals.py` under `observability`.
        """
    )


with tab_ops:
    st.subheader("Operation Packs")
    try:
        operations = api_get("/api/operations")
        for operation in operations:
            with st.expander(f"{operation['name']} - {operation['risk_level']} risk"):
                st.write(operation["description"])
                st.write("Required slots:", ", ".join(operation["required_slots"]) or "none")
                st.write("Allowed tools:", ", ".join(operation["allowed_tools"]) or "none")
                st.write("Policy namespaces:", ", ".join(operation["policy_namespaces"]) or "none")
    except Exception as exc:
        st.warning(friendly_api_error(exc))

    if health:
        st.subheader("Model Routes")
        st.json(health["routes"])
        st.caption(f"FastAPI docs: {API_BASE_URL}/docs | Health: {API_BASE_URL}/health")

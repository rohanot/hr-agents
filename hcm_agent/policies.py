from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any

from hcm_agent.models import Citation


EMBEDDING_DIMENSION = 384
LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class PolicyChunk:
    namespace: str
    title: str
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list)


def generate_local_embedding(text: str, dimension: int = EMBEDDING_DIMENSION) -> list[float]:
    """Produce a deterministic normalized vector for explicit offline fallback tests."""
    vector = []
    for idx in range(dimension):
        h = hashlib.sha256(f"{text}:{idx}".encode("utf-8")).digest()
        val = int.from_bytes(h[:4], byteorder="big", signed=False) / 4294967295.0
        vector.append(val * 2.0 - 1.0)
    magnitude = math.sqrt(sum(v * v for v in vector))
    return [v / magnitude for v in vector] if magnitude > 0 else vector


def get_embedding(text: str) -> list[float]:
    """Embed text with the configured model.

    The production path uses BGE-small locally for both document chunks and queries.
    Hash embeddings are only allowed when HCM_ALLOW_EMBEDDING_FALLBACK=true.
    """
    embedding_model = os.getenv("HCM_EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
    if embedding_model == LOCAL_EMBEDDING_MODEL:
        try:
            model = _load_local_embedding_model()
            vector = next(iter(model.embed([text])))
            return _normalize_embedding(vector)
        except Exception as exc:
            return _embedding_fallback_or_raise(text, exc)

    if os.getenv("OPENROUTER_API_KEY") and embedding_model != "local/hash-embedding":
        try:
            import litellm

            response = litellm.embedding(model=embedding_model, input=[text])
            return response["data"][0]["embedding"]
        except Exception as exc:
            return _embedding_fallback_or_raise(text, exc)

    return _embedding_fallback_or_raise(
        text,
        RuntimeError(f"Unsupported embedding model '{embedding_model}' without explicit fallback."),
    )


class RecursiveCharacterTextSplitter:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50, separators: list[str] | None = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]

    def split_text(self, text: str) -> list[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        if not separators:
            step = max(1, self.chunk_size - self.chunk_overlap)
            return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

        separator = separators[0]
        splits = text.split(separator) if separator else list(text)
        chunks = []
        current_chunk = []
        current_len = 0

        for split in splits:
            split_len = len(split)
            extra = len(separator) if current_chunk else 0
            if current_len + split_len + extra > self.chunk_size and current_chunk:
                chunks.append(separator.join(current_chunk))
                overlap_chunk = []
                overlap_len = 0
                for prev in reversed(current_chunk):
                    prev_extra = len(separator) if overlap_chunk else 0
                    if overlap_len + len(prev) + prev_extra <= self.chunk_overlap:
                        overlap_chunk.insert(0, prev)
                        overlap_len += len(prev) + prev_extra
                    else:
                        break
                current_chunk = overlap_chunk
                current_len = overlap_len
            current_chunk.append(split)
            current_len += split_len + (len(separator) if len(current_chunk) > 1 else 0)

        if current_chunk:
            chunks.append(separator.join(current_chunk))

        final_chunks = []
        for chunk in chunks:
            if len(chunk) > self.chunk_size:
                final_chunks.extend(self._split(chunk, separators[1:]))
            else:
                final_chunks.append(chunk)
        return [chunk for chunk in final_chunks if chunk.strip()]


class PolicyRetriever:
    def __init__(self, chunks: list[PolicyChunk] | None = None, database_url: str | None = None):
        self.chunks = chunks or build_default_policy_chunks()
        self.database_url = database_url

    def _retrieve_db(
        self,
        query: str,
        namespaces: tuple[str, ...],
        limit: int = 3,
        min_score: float = 0.12,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Citation]:
        embedding = get_embedding(query)
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                ns_list = list(namespaces)
                emb_str = "[" + ",".join(map(str, embedding)) + "]"
                candidate_limit = max(limit * 20, 50)
                cur.execute(
                    """
                    WITH lexical AS (
                        SELECT id, ts_rank_cd(search_vector, websearch_to_tsquery('english', %s)) AS lexical_score
                        FROM policy_chunks
                        WHERE search_vector @@ websearch_to_tsquery('english', %s)
                    ),
                    vector_ranked AS (
                        SELECT id, (1.0 - (embedding <=> %s::vector)) AS vector_score
                        FROM policy_chunks
                        WHERE namespace = ANY(%s)
                    )
                    SELECT pc.namespace, pc.title, pc.source, pc.content, pc.metadata,
                           COALESCE(v.vector_score, 0) AS vector_score,
                           COALESCE(l.lexical_score, 0) AS lexical_score
                    FROM policy_chunks pc
                    LEFT JOIN vector_ranked v ON v.id = pc.id
                    LEFT JOIN lexical l ON l.id = pc.id
                    WHERE pc.namespace = ANY(%s)
                      AND (%s::jsonb = '{}'::jsonb OR pc.metadata @> %s::jsonb)
                    ORDER BY (0.65 * COALESCE(v.vector_score, 0) + 0.35 * COALESCE(l.lexical_score, 0)) DESC
                    LIMIT %s
                    """,
                    (
                        query,
                        query,
                        emb_str,
                        ns_list,
                        ns_list,
                        _metadata_query(metadata_filter),
                        _metadata_query(metadata_filter),
                        candidate_limit,
                    ),
                )
                rows = cur.fetchall()

        citations = []
        for namespace, title, source, content, metadata, vector_score, lexical_score in rows:
            sql_score = (0.65 * float(vector_score or 0.0)) + (0.35 * float(lexical_score or 0.0))
            local_score = _local_overlap_score(query, namespace, title, source, content, metadata or {})
            score = max(sql_score, local_score)
            if score >= min_score:
                citations.append(
                    Citation(
                        source=source,
                        title=title,
                        namespace=namespace,
                        text=content,
                        score=round(score, 3),
                        metadata=metadata or {},
                    )
                )
        return sorted(citations, key=lambda item: item.score, reverse=True)[:limit]

    def retrieve(
        self,
        query: str,
        namespaces: tuple[str, ...],
        limit: int = 3,
        min_score: float = 0.12,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Citation]:
        if self.database_url:
            try:
                db_results = self._retrieve_db(query, namespaces, limit, min_score, metadata_filter)
                lexical_results = self._retrieve_lexical(query, namespaces, limit, min_score, metadata_filter)
                return _trim_weak_tail(_merge_citations(db_results, lexical_results, limit))
            except Exception:
                pass
        return _trim_weak_tail(self._retrieve_lexical(query, namespaces, limit, min_score, metadata_filter))

    def _retrieve_lexical(
        self,
        query: str,
        namespaces: tuple[str, ...],
        limit: int,
        min_score: float,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Citation]:
        query_terms = _terms(query)
        scored: list[tuple[float, PolicyChunk]] = []
        for chunk in self.chunks:
            if chunk.namespace not in namespaces or not _metadata_matches(chunk.metadata, metadata_filter):
                continue
            chunk_terms = _terms(f"{chunk.title} {chunk.text}")
            overlap = query_terms & chunk_terms
            if not overlap:
                continue
            score = len(overlap) / math.sqrt(max(len(query_terms), 1) * max(len(chunk_terms), 1))
            score += _domain_boost(query.lower(), chunk)
            if score >= min_score:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            Citation(
                source=chunk.source,
                title=chunk.title,
                namespace=chunk.namespace,
                text=chunk.text,
                score=round(score, 3),
                metadata=chunk.metadata,
            )
            for score, chunk in scored[:limit]
        ]


def _merge_citations(db_results: list[Citation], lexical_results: list[Citation], limit: int) -> list[Citation]:
    merged: dict[tuple[str, str], Citation] = {}
    for citation in [*lexical_results, *db_results]:
        key = (citation.source, citation.title)
        current = merged.get(key)
        if current is None or citation.score > current.score:
            merged[key] = citation
    return sorted(merged.values(), key=lambda item: item.score, reverse=True)[:limit]


def _trim_weak_tail(citations: list[Citation], min_ratio: float = 0.5) -> list[Citation]:
    if len(citations) <= 1:
        return citations
    top_score = max(citations[0].score, 0.0)
    if top_score <= 0:
        return citations
    threshold = top_score * min_ratio
    return [citation for citation in citations if citation.score >= threshold]


def _local_overlap_score(
    query: str,
    namespace: str,
    title: str,
    source: str,
    content: str,
    metadata: dict[str, Any],
) -> float:
    query_terms = _terms(query)
    filename = str(metadata.get("filename", ""))
    chunk_terms = _terms(f"{title} {source} {filename} {content}")
    overlap = query_terms & chunk_terms
    if not overlap:
        return 0.0
    score = len(overlap) / math.sqrt(max(len(query_terms), 1) * max(len(chunk_terms), 1))
    score += _domain_boost(query.lower(), PolicyChunk(namespace=namespace, title=title, source=source, text=content))
    if metadata.get("filename") and metadata.get("filename") != "built-in-policy":
        score += 0.05
    return score


def _load_local_embedding_model():
    if not hasattr(_load_local_embedding_model, "_model"):
        from fastembed import TextEmbedding

        _load_local_embedding_model._model = TextEmbedding(model_name=LOCAL_EMBEDDING_MODEL)
    return _load_local_embedding_model._model


def _normalize_embedding(vector: Any) -> list[float]:
    values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    floats = [float(value) for value in values]
    magnitude = math.sqrt(sum(value * value for value in floats))
    return [value / magnitude for value in floats] if magnitude > 0 else floats


def _embedding_fallback_or_raise(text: str, error: Exception) -> list[float]:
    if os.getenv("HCM_ALLOW_EMBEDDING_FALLBACK", "false").lower() in {"1", "true", "yes"}:
        return generate_local_embedding(text)
    raise RuntimeError(
        "Local embedding model BAAI/bge-small-en-v1.5 is required for RAG. "
        "Install fastembed and allow the model to download, or set "
        "HCM_ALLOW_EMBEDDING_FALLBACK=true only for offline tests."
    ) from error


def _metadata_matches(metadata: dict[str, Any], metadata_filter: dict[str, Any] | None) -> bool:
    if not metadata_filter:
        return True
    for key, expected in metadata_filter.items():
        actual = metadata.get(key)
        if isinstance(expected, list):
            if isinstance(actual, list):
                if not set(expected).issubset(set(actual)):
                    return False
            elif actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _metadata_query(metadata_filter: dict[str, Any] | None) -> str:
    return json.dumps(metadata_filter or {})


def build_default_policy_chunks() -> list[PolicyChunk]:
    return [
        PolicyChunk(
            namespace="leave",
            title="Annual leave eligibility",
            source="HR Policy Handbook v2026, sec. 2.1",
            text=(
                "Full-time employees receive 18 annual leave days per calendar year. "
                "Leave applications for three or more consecutive working days should be "
                "submitted before the planned start date and are subject to manager approval."
            ),
            metadata={"filename": "built-in-policy", "tags": ["seed"]},
        ),
        PolicyChunk(
            namespace="leave",
            title="Maternity and parental leave",
            source="HR Policy Handbook v2026, sec. 2.4",
            text=(
                "Eligible employees may apply for 26 weeks of maternity leave. Parental leave "
                "requests require HR validation and supporting documentation before approval."
            ),
            metadata={"filename": "built-in-policy", "tags": ["seed"]},
        ),
        PolicyChunk(
            namespace="payroll",
            title="Payroll query handling",
            source="HR Policy Handbook v2026, sec. 4.2",
            text=(
                "Payroll queries about payslips, tax deductions, or reimbursements must be "
                "logged through HR operations. Payroll corrections require human payroll review."
            ),
            metadata={"filename": "built-in-policy", "tags": ["seed"]},
        ),
        PolicyChunk(
            namespace="payroll",
            title="Payslip availability",
            source="HR Policy Handbook v2026, sec. 4.1",
            text="Payslips are available after payroll closure for each month.",
            metadata={"filename": "built-in-policy", "tags": ["seed"]},
        ),
        PolicyChunk(
            namespace="onboarding",
            title="Onboarding task ownership",
            source="HR Policy Handbook v2026, sec. 6.1",
            text=(
                "New hire onboarding tasks include laptop setup, identity verification, "
                "workspace access, buddy assignment, and day-one orientation."
            ),
            metadata={"filename": "built-in-policy", "tags": ["seed"]},
        ),
        PolicyChunk(
            namespace="onboarding",
            title="Joining readiness",
            source="HR Policy Handbook v2026, sec. 6.2",
            text=(
                "Critical onboarding tasks should be created at least five working days before "
                "the joining date when possible."
            ),
            metadata={"filename": "built-in-policy", "tags": ["seed"]},
        ),
    ]


def _terms(text: str) -> set[str]:
    stop = {
        "what",
        "when",
        "where",
        "with",
        "from",
        "this",
        "that",
        "have",
        "company",
        "policy",
        "please",
        "because",
        "the",
        "for",
        "and",
        "are",
        "our",
        "can",
        "how",
        "why",
        "about",
    }
    return {
        token.strip(".,?!:;()").lower()
        for token in text.split()
        if len(token.strip(".,?!:;()")) >= 3 and token.strip(".,?!:;()").lower() not in stop
    }


def _domain_boost(query: str, chunk: PolicyChunk) -> float:
    if chunk.title == "Annual leave eligibility" and any(
        token in query for token in ("day", "days", "annual", "vacation", "apply")
    ):
        return 0.08
    if chunk.title == "Maternity and parental leave" and any(
        token in query for token in ("maternity", "parental", "pregnancy")
    ):
        return 0.08
    if chunk.namespace == "payroll" and any(token in query for token in ("payslip", "tax", "salary")):
        return 0.05
    if chunk.namespace == "onboarding" and any(token in query for token in ("checklist", "laptop", "joining")):
        return 0.05
    return 0.0

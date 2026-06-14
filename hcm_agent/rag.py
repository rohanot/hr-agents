from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hcm_agent.policies import get_embedding


@dataclass
class IngestedChunk:
    namespace: str
    title: str
    source: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestedDocument:
    document_id: str
    filename: str
    namespace: str
    chunks: list[IngestedChunk]
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentIngestor:
    def __init__(self, target_tokens: int = 420, overlap_tokens: int = 70):
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens

    def ingest_bytes(
        self,
        data: bytes,
        *,
        filename: str,
        namespace: str,
        tags: list[str] | None = None,
        uploaded_by: str = "hr-operator",
    ) -> IngestedDocument:
        text_sections = self._extract_sections(data, filename)
        document_id = _document_id(filename, data)
        tags = tags or []
        chunks: list[IngestedChunk] = []

        for section_index, section in enumerate(text_sections):
            for chunk_index, chunk_text in enumerate(self._split_words(section["text"])):
                title = section["title"] or Path(filename).stem
                source = f"{filename}#{title}:chunk-{section_index + 1}-{chunk_index + 1}"
                metadata = {
                    "document_id": document_id,
                    "filename": filename,
                    "section": title,
                    "page": section.get("page"),
                    "chunk_index": len(chunks),
                    "tags": tags,
                    "uploaded_by": uploaded_by,
                }
                chunks.append(
                    IngestedChunk(
                        namespace=namespace,
                        title=title,
                        source=source,
                        text=chunk_text,
                        embedding=get_embedding(chunk_text),
                        metadata=metadata,
                    )
                )

        return IngestedDocument(
            document_id=document_id,
            filename=filename,
            namespace=namespace,
            chunks=chunks,
            metadata={"tags": tags, "uploaded_by": uploaded_by},
        )

    def _extract_sections(self, data: bytes, filename: str) -> list[dict[str, Any]]:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            text = _extract_pdf(data)
            return _page_sections(text)
        if suffix == ".docx":
            return _docx_sections(data)
        text = data.decode("utf-8", errors="ignore")
        if suffix in {".md", ".markdown"}:
            return _markdown_sections(text)
        return [{"title": Path(filename).stem, "text": text.strip(), "page": None}]

    def _split_words(self, text: str) -> list[str]:
        words = text.split()
        if not words:
            return []
        chunks = []
        step = max(1, self.target_tokens - self.overlap_tokens)
        for start in range(0, len(words), step):
            piece = words[start : start + self.target_tokens]
            if piece:
                chunks.append(" ".join(piece))
            if start + self.target_tokens >= len(words):
                break
        return chunks


class PostgresDocumentStore:
    def __init__(self, database_url: str):
        self.database_url = database_url
        self.ensure_schema()

    def ensure_schema(self) -> None:
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    """
                    SELECT
                      MAX(CASE WHEN a.attname = 'embedding' THEN a.atttypmod END) AS embedding_typmod,
                      BOOL_OR(a.attname = 'search_vector') AS has_search_vector
                    FROM pg_class c
                    JOIN pg_attribute a ON c.oid = a.attrelid
                    WHERE c.relname = 'policy_chunks'
                      AND NOT a.attisdropped
                    """
                )
                row = cur.fetchone()
                if row and row[0] is not None and (not _is_valid_embedding_typmod(row[0]) or not row[1]):
                    cur.execute("DROP TABLE IF EXISTS policy_chunks;")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS policy_documents (
                      document_id TEXT PRIMARY KEY,
                      filename TEXT NOT NULL,
                      namespace TEXT NOT NULL,
                      metadata JSONB NOT NULL DEFAULT '{}',
                      uploaded_by TEXT NOT NULL DEFAULT 'hr-operator',
                      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS policy_chunks (
                      id BIGSERIAL PRIMARY KEY,
                      document_id TEXT,
                      namespace TEXT NOT NULL,
                      title TEXT NOT NULL,
                      source TEXT NOT NULL,
                      content TEXT NOT NULL,
                      metadata JSONB NOT NULL DEFAULT '{}',
                      uploaded_by TEXT NOT NULL DEFAULT 'hr-operator',
                      embedding vector(384),
                      search_vector tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))
                      ) STORED,
                      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS policy_chunks_embedding_hnsw_idx ON policy_chunks USING hnsw (embedding vector_cosine_ops);"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS policy_chunks_search_vector_idx ON policy_chunks USING GIN (search_vector);"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS policy_chunks_metadata_idx ON policy_chunks USING GIN (metadata);"
                )
                conn.commit()

    def upsert_document(self, document: IngestedDocument) -> None:
        import json
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO policy_documents (document_id, filename, namespace, metadata, uploaded_by)
                    VALUES (%s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (document_id)
                    DO UPDATE SET filename = EXCLUDED.filename,
                                  namespace = EXCLUDED.namespace,
                                  metadata = EXCLUDED.metadata,
                                  uploaded_by = EXCLUDED.uploaded_by
                    """,
                    (
                        document.document_id,
                        document.filename,
                        document.namespace,
                        json.dumps(document.metadata),
                        document.metadata.get("uploaded_by", "hr-operator"),
                    ),
                )
                cur.execute("DELETE FROM policy_chunks WHERE document_id = %s", (document.document_id,))
                for chunk in document.chunks:
                    emb_str = "[" + ",".join(map(str, chunk.embedding)) + "]"
                    cur.execute(
                        """
                        INSERT INTO policy_chunks (
                            document_id, namespace, title, source, content, metadata, uploaded_by, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s::vector)
                        """,
                        (
                            document.document_id,
                            chunk.namespace,
                            chunk.title,
                            chunk.source,
                            chunk.text,
                            json.dumps(chunk.metadata),
                            chunk.metadata.get("uploaded_by", "hr-operator"),
                            emb_str,
                        ),
                    )
                conn.commit()

    def list_documents(self) -> list[dict[str, Any]]:
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.document_id, d.filename, d.namespace, d.metadata, d.uploaded_by,
                           d.created_at, COUNT(c.id) AS chunk_count
                    FROM policy_documents d
                    LEFT JOIN policy_chunks c ON c.document_id = d.document_id
                    GROUP BY d.document_id, d.filename, d.namespace, d.metadata, d.uploaded_by, d.created_at
                    ORDER BY d.created_at DESC
                    """
                )
                rows = cur.fetchall()
        return [
            {
                "document_id": row[0],
                "filename": row[1],
                "namespace": row[2],
                "metadata": row[3] or {},
                "uploaded_by": row[4],
                "created_at": row[5].isoformat() if row[5] else None,
                "chunk_count": row[6],
            }
            for row in rows
        ]

    def delete_document(self, document_id: str) -> bool:
        import psycopg

        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM policy_chunks WHERE document_id = %s", (document_id,))
                cur.execute("DELETE FROM policy_documents WHERE document_id = %s", (document_id,))
                deleted = cur.rowcount > 0
                conn.commit()
        return deleted


def _document_id(filename: str, data: bytes) -> str:
    return hashlib.sha256(filename.encode("utf-8") + b":" + data).hexdigest()[:16]


def _is_valid_embedding_typmod(typmod: int | None) -> bool:
    # pgvector reports vector(384) as atttypmod 384 in current releases.
    return typmod in (-1, 384)


def _markdown_sections(text: str) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    current_title = "Document"
    current_lines: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
        if match and current_lines:
            sections.append({"title": current_title, "text": "\n".join(current_lines).strip(), "page": None})
            current_lines = []
        if match:
            current_title = match.group(2).strip()
        else:
            current_lines.append(line)
    if current_lines:
        sections.append({"title": current_title, "text": "\n".join(current_lines).strip(), "page": None})
    return [item for item in sections if item["text"]]


def _page_sections(text: str) -> list[dict[str, Any]]:
    pages = text.split("\f")
    return [
        {"title": f"Page {index}", "text": page.strip(), "page": index}
        for index, page in enumerate(pages, start=1)
        if page.strip()
    ]


def _extract_pdf(data: bytes) -> str:
    try:
        import pypdf
        import io

        reader = pypdf.PdfReader(io.BytesIO(data))
        return "\f".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        return data.decode("utf-8", errors="ignore")


def _docx_sections(data: bytes) -> list[dict[str, Any]]:
    try:
        import docx
        import io

        document = docx.Document(io.BytesIO(data))
        sections: list[dict[str, Any]] = []
        current_title = "Document"
        current_lines: list[str] = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            if paragraph.style and paragraph.style.name.lower().startswith("heading"):
                if current_lines:
                    sections.append({"title": current_title, "text": "\n".join(current_lines), "page": None})
                    current_lines = []
                current_title = text
            else:
                current_lines.append(text)
        if current_lines:
            sections.append({"title": current_title, "text": "\n".join(current_lines), "page": None})
        return sections
    except Exception:
        text = data.decode("utf-8", errors="ignore")
        return [{"title": "Document", "text": text, "page": None}] if text.strip() else []

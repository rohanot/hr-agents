from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcm_agent.rag import DocumentIngestor, PostgresDocumentStore


def seed() -> None:
    database_url = os.getenv("DATABASE_URL", "postgresql://hcm:hcm@localhost:5432/hcm_agent")
    doc_path = Path("docs/hr_policy_document.md")
    if not doc_path.exists():
        print(f"Error: Policy document not found at {doc_path}")
        return

    content = doc_path.read_bytes()
    store = PostgresDocumentStore(database_url)

    sections = doc_path.read_text(encoding="utf-8").split("## ")
    inserted = 0
    for section in sections[1:]:
        lines = section.strip().splitlines()
        if not lines:
            continue
        header = lines[0]
        match = re.search(r"\[Namespace:\s*([^\]]+)\]\s*(.*)", header)
        if not match:
            continue
        namespace = match.group(1).strip()
        title = match.group(2).strip()
        section_text = f"# {title}\n\n" + "\n".join(lines[1:]).strip()
        document = DocumentIngestor().ingest_bytes(
            section_text.encode("utf-8"),
            filename=f"seed-{namespace}-{_slug(title)}.md",
            namespace=namespace,
            tags=["seed", "hr-policy"],
            uploaded_by="seed-script",
        )
        store.upsert_document(document)
        inserted += len(document.chunks)

    if inserted == 0:
        document = DocumentIngestor().ingest_bytes(
            content,
            filename=doc_path.name,
            namespace="general",
            tags=["seed", "hr-policy"],
            uploaded_by="seed-script",
        )
        store.upsert_document(document)
        inserted = len(document.chunks)
    print(f"Database seeding completed successfully with {inserted} chunks.")


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


if __name__ == "__main__":
    seed()

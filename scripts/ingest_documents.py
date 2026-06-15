#!/usr/bin/env python3
"""Standalone document ingestion script.

Usage:
    python scripts/ingest_documents.py
"""
import asyncio
import os
import sys

# Allow imports from project root when run as a script
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv

load_dotenv()

from app.constants import (
    HF_EMBEDDING_MODEL,
    GUIDELINE_TYPE_EM,
    GUIDELINE_TYPE_HAAD,
    GUIDELINE_TYPE_JAWDA,
    SOURCE_AMA_2021,
    SOURCE_CMS_1997,
    SOURCE_HAAD,
    SOURCE_JAWDA_CERT,
    SOURCE_JAWDA_CODING,
    WEIGHT_DEFAULT,
    WEIGHT_HAAD,
    WEIGHT_JAWDA,
)
from app.db.client import close_client, get_client
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import embed_documents, get_embedding_model
from app.ingestion.pdf_parser import parse_pdf

_DOCUMENT_MAP = {
    "ama": (SOURCE_AMA_2021, GUIDELINE_TYPE_EM, WEIGHT_DEFAULT),
    "1997": (SOURCE_CMS_1997, GUIDELINE_TYPE_EM, WEIGHT_DEFAULT),
    "cms": (SOURCE_CMS_1997, GUIDELINE_TYPE_EM, WEIGHT_DEFAULT),
    "coding_process": (SOURCE_JAWDA_CODING, GUIDELINE_TYPE_JAWDA, WEIGHT_JAWDA),
    "jawda_cert": (SOURCE_JAWDA_CERT, GUIDELINE_TYPE_JAWDA, WEIGHT_JAWDA),
    "jawda": (SOURCE_JAWDA_CODING, GUIDELINE_TYPE_JAWDA, WEIGHT_JAWDA),
    "haad": (SOURCE_HAAD, GUIDELINE_TYPE_HAAD, WEIGHT_HAAD),
}

_BATCH_SIZE = 50


def _resolve_document_meta(filename: str) -> tuple[str, str, float]:
    lower = filename.lower()
    for key, meta in _DOCUMENT_MAP.items():
        if key in lower:
            return meta
    return (filename, GUIDELINE_TYPE_EM, WEIGHT_DEFAULT)


async def main() -> None:
    print(f"Loading embedding model: {HF_EMBEDDING_MODEL}")
    get_embedding_model()

    documents_dir = os.path.join(os.path.dirname(__file__), "..", "documents")
    documents_dir = os.path.abspath(documents_dir)

    pdf_files = sorted(f for f in os.listdir(documents_dir) if f.lower().endswith(".pdf"))

    if not pdf_files:
        print(f"No PDF files found in {documents_dir}")
        return

    client = await get_client()
    total_chunks_inserted = 0
    documents_processed = 0

    for pdf_file in pdf_files:
        source, guideline_type, default_weight = _resolve_document_meta(pdf_file)

        existing = (
            await client.table("guideline_chunks")
            .select("id")
            .eq("source", source)
            .limit(1)
            .execute()
        )
        if existing.data:
            print(f"[SKIP] {pdf_file} — '{source}' already exists in database")
            continue

        pdf_path = os.path.join(documents_dir, pdf_file)
        print(f"[PARSE] {pdf_file}")
        pages = parse_pdf(pdf_path)

        chunks = chunk_pages(
            pages,
            source=source,
            guideline_type=guideline_type,
            default_weight=default_weight,
        )
        print(f"        {len(chunks)} chunks generated")

        contents = [c["content"] for c in chunks]
        print(f"        Embedding {len(contents)} chunks...")
        embeddings = await embed_documents(contents)

        records = []
        for chunk, embedding in zip(chunks, embeddings):
            records.append({
                "source": chunk["source"],
                "section": chunk["section"],
                "page": chunk["page"],
                "content": chunk["content"],
                "embedding": embedding,
                "priority_weight": chunk["priority_weight"],
                "guideline_type": chunk["guideline_type"],
            })

        inserted = 0
        for i in range(0, len(records), _BATCH_SIZE):
            batch = records[i: i + _BATCH_SIZE]
            await client.table("guideline_chunks").insert(batch).execute()
            inserted += len(batch)
            print(f"        Inserted batch {i // _BATCH_SIZE + 1} ({inserted}/{len(records)})")

        print(f"[DONE]  {pdf_file} → {inserted} chunks inserted as '{source}'")
        total_chunks_inserted += inserted
        documents_processed += 1

    await close_client()

    print()
    print("=" * 60)
    print(f"Summary: {documents_processed} document(s) processed, {total_chunks_inserted} chunk(s) inserted")


if __name__ == "__main__":
    asyncio.run(main())

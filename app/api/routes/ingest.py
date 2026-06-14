import os

from fastapi import APIRouter

from app.constants import (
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
from app.db.client import get_client
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import embed_documents
from app.ingestion.pdf_parser import parse_pdf
from app.models.schemas import IngestResponse

router = APIRouter()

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


async def run_ingestion() -> dict:
    documents_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "documents")
    documents_dir = os.path.abspath(documents_dir)

    pdf_files = [f for f in os.listdir(documents_dir) if f.lower().endswith(".pdf")]

    client = await get_client()
    total_chunks_inserted = 0
    documents_processed = 0

    for pdf_file in pdf_files:
        source, guideline_type, default_weight = _resolve_document_meta(pdf_file)

        existing = await client.table("guideline_chunks").select("id").eq("source", source).limit(1).execute()
        if existing.data:
            print(f"Skipping {pdf_file} — already ingested as '{source}'")
            continue

        pdf_path = os.path.join(documents_dir, pdf_file)
        print(f"Parsing {pdf_file}...")
        pages = parse_pdf(pdf_path)

        chunks = chunk_pages(pages, source=source, guideline_type=guideline_type, default_weight=default_weight)
        print(f"  {len(chunks)} chunks generated")

        contents = [c["content"] for c in chunks]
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

        print(f"  Inserted {inserted} chunks for '{source}'")
        total_chunks_inserted += inserted
        documents_processed += 1

    return {
        "status": "complete",
        "chunks_inserted": total_chunks_inserted,
        "documents_processed": documents_processed,
    }


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents() -> IngestResponse:
    result = await run_ingestion()
    return IngestResponse(**result)

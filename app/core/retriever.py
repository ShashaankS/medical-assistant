import logging

from fastapi import HTTPException

from app.constants import DEFAULT_MATCH_COUNT, DEFAULT_MATCH_THRESHOLD

logger = logging.getLogger(__name__)
from app.db.client import get_client
from app.ingestion.embedder import embed_query


async def retrieve(
    query: str,
    guideline_type: str | None = None,
    top_k: int = DEFAULT_MATCH_COUNT,
) -> list[dict]:
    try:
        embedding = await embed_query(query)
        logger.info("embed_query returned %d dims", len(embedding))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}") from exc

    try:
        client = await get_client()
        response = await client.rpc(
            "match_chunks",
            {
                "query_embedding": embedding,
                "match_threshold": DEFAULT_MATCH_THRESHOLD,
                "match_count": top_k,
                "filter_guideline_type": guideline_type,
            },
        ).execute()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}") from exc

    chunks: list[dict] = response.data or []

    logger.info("retrieve returning %d chunk(s) (guideline_type=%s)", len(chunks), guideline_type)
    if chunks:
        sims = [round(c.get("similarity", 0.0), 3) for c in chunks]
        logger.info("similarities: %s", sims)

    return chunks

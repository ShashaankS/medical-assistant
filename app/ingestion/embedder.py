import asyncio

from google.genai import types

from app.constants import (
    EMBEDDING_DIMENSIONS,
    GEMINI_EMBEDDING_MODEL,
    MAX_EMBED_BATCH_SIZE,
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
)
from app.core.gemini_client import get_gemini_client

_MAX_RETRIES = 3
_RETRY_DELAY = 2.0


async def _embed_batch_with_retry(batch: list[str], task_type: str) -> list[list[float]]:
    client = get_gemini_client()
    for attempt in range(_MAX_RETRIES):
        try:
            result = await client.aio.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBEDDING_DIMENSIONS,
                ),
            )
            return [e.values for e in result.embeddings]
        except Exception as exc:
            is_rate_limit = "429" in str(exc) or "quota" in str(exc).lower() or "rate" in str(exc).lower()
            if is_rate_limit and attempt < _MAX_RETRIES - 1:
                await asyncio.sleep(_RETRY_DELAY)
                continue
            raise
    raise RuntimeError("Embedding failed after maximum retries")


async def embed_documents(texts: list[str]) -> list[list[float]]:
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), MAX_EMBED_BATCH_SIZE):
        batch = texts[i: i + MAX_EMBED_BATCH_SIZE]
        embeddings = await _embed_batch_with_retry(batch, TASK_TYPE_DOCUMENT)
        all_embeddings.extend(embeddings)
    return all_embeddings


async def embed_query(text: str) -> list[float]:
    client = get_gemini_client()
    for attempt in range(_MAX_RETRIES):
        try:
            result = await client.aio.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type=TASK_TYPE_QUERY,
                    output_dimensionality=EMBEDDING_DIMENSIONS,
                ),
            )
            return result.embeddings[0].values
        except Exception as exc:
            is_rate_limit = "429" in str(exc) or "quota" in str(exc).lower() or "rate" in str(exc).lower()
            if is_rate_limit and attempt < _MAX_RETRIES - 1:
                await asyncio.sleep(_RETRY_DELAY)
                continue
            raise
    raise RuntimeError("Query embedding failed after maximum retries")

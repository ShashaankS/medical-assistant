import asyncio
from collections import OrderedDict
from functools import partial

from sentence_transformers import SentenceTransformer

from app.constants import BGE_QUERY_INSTRUCTION, HF_EMBEDDING_MODEL, MAX_EMBED_BATCH_SIZE

_QUERY_CACHE_SIZE = 512

_model: SentenceTransformer | None = None
_query_cache: OrderedDict[str, list[float]] = OrderedDict()


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(HF_EMBEDDING_MODEL)
    return _model


def _encode_sync(texts: list[str]) -> list[list[float]]:
    return get_embedding_model().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


def _cache_get(key: str) -> list[float] | None:
    if key in _query_cache:
        _query_cache.move_to_end(key)
        return _query_cache[key]
    return None


def _cache_put(key: str, value: list[float]) -> None:
    _query_cache[key] = value
    _query_cache.move_to_end(key)
    if len(_query_cache) > _QUERY_CACHE_SIZE:
        _query_cache.popitem(last=False)


async def embed_documents(texts: list[str]) -> list[list[float]]:
    loop = asyncio.get_running_loop()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), MAX_EMBED_BATCH_SIZE):
        batch = texts[i: i + MAX_EMBED_BATCH_SIZE]
        embeddings = await loop.run_in_executor(None, _encode_sync, batch)
        all_embeddings.extend(embeddings)
    return all_embeddings


async def embed_query(text: str) -> list[float]:
    cached = _cache_get(text)
    if cached is not None:
        return cached

    loop = asyncio.get_running_loop()
    prefixed = f"{BGE_QUERY_INSTRUCTION}{text}"
    embeddings = await loop.run_in_executor(None, _encode_sync, [prefixed])
    result = embeddings[0]
    _cache_put(text, result)
    return result

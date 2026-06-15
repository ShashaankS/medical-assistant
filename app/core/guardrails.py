import logging
import re

from app.constants import (
    AMA_2021_CPT_CODES,
    DEFAULT_MATCH_THRESHOLD,
    MAX_ANSWER_SENTENCES,
    SOURCE_AMA_2021,
)

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def check_retrieval_confidence(chunks: list[dict]) -> bool:
    if not chunks:
        logger.debug("GUARDRAILS: no chunks")
        return False
    best = max(c.get("similarity", 0.0) for c in chunks)
    logger.debug(
        "GUARDRAILS: best=%.3f threshold=%.3f pass=%s",
        best, DEFAULT_MATCH_THRESHOLD, best >= DEFAULT_MATCH_THRESHOLD,
    )
    return best >= DEFAULT_MATCH_THRESHOLD


def count_sentences(text: str) -> int:
    parts = _SENTENCE_SPLIT.split(text.strip())
    return len([p for p in parts if p.strip()])


def enforce_max_sentences(text: str, max: int = MAX_ANSWER_SENTENCES) -> str:
    if count_sentences(text) <= max:
        return text
    parts = _SENTENCE_SPLIT.split(text.strip())
    kept = []
    for part in parts:
        if not part.strip():
            continue
        kept.append(part)
        if len(kept) >= max:
            break
    result = " ".join(kept)
    if result and not result[-1] in ".!?":
        result += "."
    return result


def check_ama_precedence(chunks: list[dict], query: str) -> list[dict]:
    query_has_cpt = any(code in query for code in AMA_2021_CPT_CODES)
    if not query_has_cpt:
        return chunks
    ama_chunks = [c for c in chunks if c.get("source") == SOURCE_AMA_2021]
    if not ama_chunks:
        return chunks
    return ama_chunks


def validate_citation(citation: dict) -> bool:
    source = citation.get("source")
    section = citation.get("section")
    page = citation.get("page")
    return bool(source and section and page is not None and page != "")

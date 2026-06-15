import logging
import re

from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage

from app.constants import MAX_ANSWER_SENTENCES, NOT_ENOUGH_INFO_RESPONSE
from app.core.gemini_client import get_gemini_client
from app.core.guardrails import enforce_max_sentences, validate_citation

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are a clinical coding assistant for UAE healthcare providers.\n"
    "Answer ONLY what was asked. Do not volunteer unrequested information.\n"
    "Use ONLY the guideline excerpts provided in the prompt. Never use outside knowledge.\n"
    "Your answer must be a maximum of 4 sentences.\n"
    "You must end every answer with exactly this format on a new line:\n"
    "[Source: <source name>, Section: <section name>, Page: <page number>]\n"
    "If the excerpts contain NO information relevant to the question whatsoever, respond with exactly:\n"
    "INSUFFICIENT_CONTEXT\n"
    "If the excerpts contain partial or related information, use it to answer as completely as possible.\n"
    "Never invent clinical rules, thresholds, code requirements, or audit criteria."
)

_CITATION_PATTERN = re.compile(
    r"\[Source:\s*(.+?),\s*Section:\s*(.+?),\s*Page:\s*(\d+)\]",
    re.IGNORECASE,
)


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for chunk in chunks:
        parts.append(
            f"Source: {chunk.get('source')}\n"
            f"Section: {chunk.get('section')}\n"
            f"Page: {chunk.get('page')}\n"
            f"Content: {chunk.get('content')}\n"
        )
    return "\n---\n".join(parts)


def _parse_citation(text: str) -> dict | None:
    match = _CITATION_PATTERN.search(text)
    if not match:
        return None
    return {
        "source": match.group(1).strip(),
        "section": match.group(2).strip(),
        "page": int(match.group(3).strip()),
    }


async def synthesize(
    question: str,
    chunks: list[dict],
    context_type: str = "general",
) -> dict:
    context = _build_context(chunks)
    messages = [
        SystemMessage(content=_SYSTEM_INSTRUCTION),
        HumanMessage(content=f"Question: {question}\n\nGuideline Excerpts:\n{context}"),
    ]

    try:
        response = await get_gemini_client().ainvoke(messages)
        response_text = response.content.strip()
        logger.info("Gemini raw response: %r", response_text[:200])
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Synthesis failed") from exc

    if response_text == "INSUFFICIENT_CONTEXT":
        return {"answer": NOT_ENOUGH_INFO_RESPONSE, "citation": None}

    citation_match = _CITATION_PATTERN.search(response_text)
    if citation_match:
        citation = {
            "source": citation_match.group(1).strip(),
            "section": citation_match.group(2).strip(),
            "page": int(citation_match.group(3).strip()),
        }
        answer_text = response_text[: citation_match.start()].strip()
    else:
        citation = None
        answer_text = response_text

    answer_text = enforce_max_sentences(answer_text, MAX_ANSWER_SENTENCES)

    if citation is None or not validate_citation(citation):
        logger.warning(
            "Citation missing or invalid — returning answer without citation. response=%r",
            response_text[:200],
        )
        return {"answer": answer_text, "citation": None}

    return {"answer": answer_text, "citation": citation}

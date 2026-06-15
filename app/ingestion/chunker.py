from transformers import AutoTokenizer

from app.constants import (
    AMA_2021_CPT_CODES,
    HF_EMBEDDING_MODEL,
    SOURCE_AMA_2021,
    WEIGHT_AMA_2021,
    WEIGHT_DEFAULT,
)

_CHUNK_MAX_TOKENS = 400
_CHUNK_OVERLAP_TOKENS = 50
_MIN_CHUNK_TOKENS = 50

_tokenizer: AutoTokenizer | None = None


def _get_tokenizer() -> AutoTokenizer:
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(HF_EMBEDDING_MODEL)
    return _tokenizer


def _token_count(text: str) -> int:
    return len(_get_tokenizer().encode(text, add_special_tokens=False))


def _sliding_window(words: list[str], max_tokens: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += max_tokens - overlap
    return chunks


def _compute_priority_weight(content: str, source: str) -> float:
    if source == SOURCE_AMA_2021:
        for code in AMA_2021_CPT_CODES:
            if code in content:
                return WEIGHT_AMA_2021
        return WEIGHT_DEFAULT
    return WEIGHT_DEFAULT


def chunk_pages(
    pages: list[dict],
    source: str,
    guideline_type: str,
    default_weight: float,
) -> list[dict]:
    chunks = []

    for page_data in pages:
        text = page_data["text"]
        section = page_data["section"]
        page_num = page_data["page"]

        words = text.split()
        if _token_count(text) <= _CHUNK_MAX_TOKENS:
            sub_texts = [text]
        else:
            sub_texts = _sliding_window(words, _CHUNK_MAX_TOKENS, _CHUNK_OVERLAP_TOKENS)

        for sub_text in sub_texts:
            if _token_count(sub_text) < _MIN_CHUNK_TOKENS:
                continue

            weight = _compute_priority_weight(sub_text, source)
            if weight == WEIGHT_DEFAULT and source != SOURCE_AMA_2021:
                weight = default_weight

            chunks.append({
                "source": source,
                "section": section,
                "page": page_num,
                "content": sub_text,
                "guideline_type": guideline_type,
                "priority_weight": weight,
            })

    return chunks

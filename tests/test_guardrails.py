import pytest

from app.constants import SOURCE_AMA_2021, SOURCE_CMS_1997
from app.core.guardrails import (
    check_ama_precedence,
    check_retrieval_confidence,
    count_sentences,
    enforce_max_sentences,
    validate_citation,
)


def test_enforce_max_sentences_truncates():
    text = (
        "First sentence here. Second sentence follows. Third sentence is next. "
        "Fourth sentence appears. Fifth sentence arrives. Sixth sentence ends."
    )
    result = enforce_max_sentences(text, max=4)
    assert count_sentences(result) == 4


def test_enforce_max_sentences_passthrough():
    text = "First sentence. Second sentence. Third sentence."
    result = enforce_max_sentences(text, max=4)
    assert result == text


def test_low_confidence_check_fails(low_confidence_chunks):
    assert check_retrieval_confidence(low_confidence_chunks) is False


def test_high_confidence_check_passes(sample_chunks):
    assert check_retrieval_confidence(sample_chunks) is True


def test_ama_precedence_filters_correctly(sample_chunks):
    cms_chunk = {
        "id": "cms-1",
        "source": SOURCE_CMS_1997,
        "section": "Documentation",
        "page": 3,
        "content": "History and physical examination are required for 99214.",
        "priority_weight": 1.0,
        "guideline_type": "em_coding",
        "similarity": 0.80,
    }
    mixed = sample_chunks + [cms_chunk]
    result = check_ama_precedence(mixed, "What does 99214 require?")
    sources = {c["source"] for c in result}
    assert SOURCE_CMS_1997 not in sources
    assert SOURCE_AMA_2021 in sources


def test_ama_precedence_no_op_without_cpt(sample_chunks):
    query = "What is the JAWDA audit process?"
    result = check_ama_precedence(sample_chunks, query)
    assert result == sample_chunks


def test_validate_citation_passes():
    citation = {"source": "AMA 2021 E/M Office Outpatient", "section": "MDM", "page": 12}
    assert validate_citation(citation) is True


def test_validate_citation_fails_missing_page():
    citation = {"source": "AMA 2021 E/M Office Outpatient", "section": "MDM", "page": None}
    assert validate_citation(citation) is False


def test_check_retrieval_confidence_empty_list():
    assert check_retrieval_confidence([]) is False


def test_count_sentences_basic():
    text = "First sentence. Second sentence. Third sentence."
    assert count_sentences(text) == 3

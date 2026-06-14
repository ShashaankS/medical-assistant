import pytest
from unittest.mock import AsyncMock, MagicMock, patch, call

from app.constants import NOT_ENOUGH_INFO_RESPONSE, SOURCE_AMA_2021, SOURCE_CMS_1997
from app.models.schemas import QuestionInput


_SYNTHESIS_RESULT = {
    "answer": "The 99214 visit level requires moderate MDM or 30 minutes of total time.",
    "citation": {
        "source": SOURCE_AMA_2021,
        "section": "Office Outpatient E/M",
        "page": 12,
    },
}

_CMS_CHUNK = {
    "id": "cms-chunk",
    "source": SOURCE_CMS_1997,
    "section": "Documentation Requirements",
    "page": 5,
    "content": "The 1997 guidelines require a detailed history and examination.",
    "priority_weight": 1.0,
    "guideline_type": "em_coding",
    "similarity": 0.78,
}


@pytest.mark.asyncio
async def test_returns_answer_with_citation(sample_chunks):
    with (
        patch("app.api.routes.question.retrieve", new=AsyncMock(return_value=sample_chunks)),
        patch("app.api.routes.question.synthesize", new=AsyncMock(return_value=_SYNTHESIS_RESULT)),
        patch("app.api.routes.question.get_client", new=AsyncMock(return_value=MagicMock(
            table=MagicMock(return_value=MagicMock(
                insert=MagicMock(return_value=MagicMock(
                    execute=AsyncMock(return_value=MagicMock(data=[]))
                ))
            ))
        ))),
    ):
        from app.api.routes.question import ask_question
        result = await ask_question(QuestionInput(question="What does 99214 require?"))

    assert result.answer
    assert result.citation is not None


@pytest.mark.asyncio
async def test_ama_supersedes_1997(sample_chunks):
    mixed_chunks = sample_chunks + [_CMS_CHUNK]
    question = "What documentation is needed for 99214?"

    captured_chunks = {}

    async def fake_synthesize(question, chunks, context_type="general"):
        captured_chunks["chunks"] = chunks
        return _SYNTHESIS_RESULT

    with (
        patch("app.api.routes.question.retrieve", new=AsyncMock(return_value=mixed_chunks)),
        patch("app.api.routes.question.synthesize", new=AsyncMock(side_effect=fake_synthesize)),
        patch("app.api.routes.question.get_client", new=AsyncMock(return_value=MagicMock(
            table=MagicMock(return_value=MagicMock(
                insert=MagicMock(return_value=MagicMock(
                    execute=AsyncMock(return_value=MagicMock(data=[]))
                ))
            ))
        ))),
    ):
        from app.api.routes.question import ask_question
        await ask_question(QuestionInput(question=question))

    used_chunks = captured_chunks["chunks"]
    sources_used = {c["source"] for c in used_chunks}
    assert SOURCE_CMS_1997 not in sources_used
    assert SOURCE_AMA_2021 in sources_used


@pytest.mark.asyncio
async def test_low_confidence_returns_fallback(low_confidence_chunks):
    with patch("app.api.routes.question.retrieve", new=AsyncMock(return_value=low_confidence_chunks)):
        from app.api.routes.question import ask_question
        result = await ask_question(QuestionInput(question="What are the MDM requirements?"))

    assert result.answer == NOT_ENOUGH_INFO_RESPONSE
    assert result.citation is None


@pytest.mark.asyncio
async def test_guideline_type_filter_applied(sample_chunks):
    retrieve_mock = AsyncMock(return_value=sample_chunks)

    with (
        patch("app.api.routes.question.retrieve", new=retrieve_mock),
        patch("app.api.routes.question.synthesize", new=AsyncMock(return_value=_SYNTHESIS_RESULT)),
        patch("app.api.routes.question.get_client", new=AsyncMock(return_value=MagicMock(
            table=MagicMock(return_value=MagicMock(
                insert=MagicMock(return_value=MagicMock(
                    execute=AsyncMock(return_value=MagicMock(data=[]))
                ))
            ))
        ))),
    ):
        from app.api.routes.question import ask_question
        await ask_question(QuestionInput(question="What is JAWDA?", guideline_type="jawda"))

    retrieve_mock.assert_called_once_with("What is JAWDA?", guideline_type="jawda")

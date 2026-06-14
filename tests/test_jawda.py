import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.constants import GUIDELINE_TYPE_JAWDA, NOT_ENOUGH_INFO_RESPONSE, SOURCE_JAWDA_CODING
from app.models.schemas import QuestionInput

_JAWDA_CHUNKS = [
    {
        "id": "jawda-1",
        "source": SOURCE_JAWDA_CODING,
        "section": "LAMA Documentation Requirements",
        "page": 22,
        "content": (
            "The LAMA (Left Against Medical Advice) form must be completed and signed "
            "by the patient or legal guardian. Missing LAMA documentation results in a "
            "deduction of 2 points in the JAWDA audit scoring matrix."
        ),
        "priority_weight": 5.0,
        "guideline_type": GUIDELINE_TYPE_JAWDA,
        "similarity": 0.88,
    }
]

_SYNTHESIS_RESULT = {
    "answer": "A missing LAMA form results in a 2-point deduction in the JAWDA audit.",
    "citation": {
        "source": SOURCE_JAWDA_CODING,
        "section": "LAMA Documentation Requirements",
        "page": 22,
    },
}


@pytest.mark.asyncio
async def test_jawda_question_uses_jawda_chunks():
    retrieve_mock = AsyncMock(return_value=_JAWDA_CHUNKS)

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
        await ask_question(QuestionInput(
            question="What score will we get if the LAMA form is missing?",
            guideline_type="jawda",
        ))

    retrieve_mock.assert_called_once_with(
        "What score will we get if the LAMA form is missing?",
        guideline_type="jawda",
    )


@pytest.mark.asyncio
async def test_jawda_citation_from_correct_source():
    with (
        patch("app.api.routes.question.retrieve", new=AsyncMock(return_value=_JAWDA_CHUNKS)),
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
        result = await ask_question(QuestionInput(
            question="What score will we get if the LAMA form is missing?",
            guideline_type="jawda",
        ))

    assert result.citation is not None
    assert "JAWDA" in result.citation.source


@pytest.mark.asyncio
async def test_missing_lama_answer_non_empty():
    with (
        patch("app.api.routes.question.retrieve", new=AsyncMock(return_value=_JAWDA_CHUNKS)),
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
        result = await ask_question(QuestionInput(
            question="What is the impact of a missing LAMA form?",
            guideline_type="jawda",
        ))

    assert result.answer != NOT_ENOUGH_INFO_RESPONSE
    assert len(result.answer) > 0

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from app.constants import NOT_ENOUGH_INFO_RESPONSE, SOURCE_AMA_2021
from app.core.analyzer import analyze_encounter
from app.models.schemas import EncounterInput


_SYNTHESIS_RESULT = {
    "answer": "The 99214 code requires moderate medical decision making or 30 minutes of total time.",
    "citation": {
        "source": SOURCE_AMA_2021,
        "section": "Office Outpatient E/M",
        "page": 12,
    },
}


@pytest.mark.asyncio
async def test_valid_99214_returns_supported(valid_encounter, sample_chunks):
    with (
        patch("app.core.analyzer.retrieve", new=AsyncMock(return_value=sample_chunks)),
        patch("app.core.analyzer.synthesize", new=AsyncMock(return_value=_SYNTHESIS_RESULT)),
        patch("app.core.analyzer.get_client", new=AsyncMock(return_value=MagicMock(
            table=MagicMock(return_value=MagicMock(
                insert=MagicMock(return_value=MagicMock(
                    execute=AsyncMock(return_value=MagicMock(data=[]))
                ))
            ))
        ))),
    ):
        result = await analyze_encounter(valid_encounter)

    assert result.code_supported is True
    assert result.denial_risk == "low"


@pytest.mark.asyncio
async def test_missing_documentation_flagged(invalid_encounter, sample_chunks):
    with (
        patch("app.core.analyzer.retrieve", new=AsyncMock(return_value=sample_chunks)),
        patch("app.core.analyzer.synthesize", new=AsyncMock(return_value=_SYNTHESIS_RESULT)),
        patch("app.core.analyzer.get_client", new=AsyncMock(return_value=MagicMock(
            table=MagicMock(return_value=MagicMock(
                insert=MagicMock(return_value=MagicMock(
                    execute=AsyncMock(return_value=MagicMock(data=[]))
                ))
            ))
        ))),
    ):
        result = await analyze_encounter(invalid_encounter)

    assert len(result.documentation_gaps) > 0


@pytest.mark.asyncio
async def test_denial_risk_high_on_poor_docs(invalid_encounter, sample_chunks):
    with (
        patch("app.core.analyzer.retrieve", new=AsyncMock(return_value=sample_chunks)),
        patch("app.core.analyzer.synthesize", new=AsyncMock(return_value=_SYNTHESIS_RESULT)),
        patch("app.core.analyzer.get_client", new=AsyncMock(return_value=MagicMock(
            table=MagicMock(return_value=MagicMock(
                insert=MagicMock(return_value=MagicMock(
                    execute=AsyncMock(return_value=MagicMock(data=[]))
                ))
            ))
        ))),
    ):
        result = await analyze_encounter(invalid_encounter)

    assert result.denial_risk == "high"


@pytest.mark.asyncio
async def test_citation_always_present(valid_encounter, sample_chunks):
    with (
        patch("app.core.analyzer.retrieve", new=AsyncMock(return_value=sample_chunks)),
        patch("app.core.analyzer.synthesize", new=AsyncMock(return_value=_SYNTHESIS_RESULT)),
        patch("app.core.analyzer.get_client", new=AsyncMock(return_value=MagicMock(
            table=MagicMock(return_value=MagicMock(
                insert=MagicMock(return_value=MagicMock(
                    execute=AsyncMock(return_value=MagicMock(data=[]))
                ))
            ))
        ))),
    ):
        result = await analyze_encounter(valid_encounter)

    assert result.citation is not None
    assert result.citation.source
    assert result.citation.section
    assert result.citation.page is not None


@pytest.mark.asyncio
async def test_low_confidence_returns_unknown(valid_encounter, low_confidence_chunks):
    with patch("app.core.analyzer.retrieve", new=AsyncMock(return_value=low_confidence_chunks)):
        result = await analyze_encounter(valid_encounter)

    assert result.denial_risk == "unknown"
    assert result.code_supported is None
    assert result.answer == NOT_ENOUGH_INFO_RESPONSE

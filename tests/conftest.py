import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.constants import SOURCE_AMA_2021, SOURCE_CMS_1997
from app.models.schemas import DocumentationFields, EncounterInput


@pytest.fixture
def valid_encounter() -> EncounterInput:
    return EncounterInput(
        visit_type="office",
        chief_complaint="Hypertension follow-up",
        diagnoses=["I10 Essential hypertension", "E11.9 Type 2 diabetes"],
        procedures=["99214"],
        documentation=DocumentationFields(
            HPI=(
                "Patient presents for hypertension follow-up. "
                "Blood pressure has been elevated for the past two weeks despite medication. "
                "Patient reports occasional headaches in the morning. "
                "No chest pain or shortness of breath reported. "
                "Last visit was three months ago with stable readings."
            ),
            exam=(
                "Vital signs: BP 148/92, HR 78, RR 16, Temp 98.6F, SpO2 98%. "
                "General: Alert, oriented, no acute distress. "
                "Cardiovascular: Regular rate and rhythm, no murmurs, rubs, or gallops. "
                "Respiratory: Clear to auscultation bilaterally. "
                "Extremities: No edema, peripheral pulses intact. "
                "Neurological: Cranial nerves intact, no focal deficits."
            ),
            assessment=(
                "Hypertension with moderate complexity decision making — medication adjustment required. "
                "Risk of cardiovascular complication warrants close monitoring. "
                "Complexity of data reviewed includes lab trends and medication history."
            ),
        ),
        billed_code="99214",
    )


@pytest.fixture
def invalid_encounter() -> EncounterInput:
    return EncounterInput(
        visit_type="office",
        chief_complaint="Follow-up",
        diagnoses=[],
        procedures=["99214"],
        documentation=DocumentationFields(
            HPI="Patient came in for a follow-up.",
            exam="",
            assessment="Doing okay.",
        ),
        billed_code="99214",
    )


@pytest.fixture
def sample_chunks() -> list[dict]:
    return [
        {
            "id": "chunk-1",
            "source": SOURCE_AMA_2021,
            "section": "Office Outpatient E/M",
            "page": 12,
            "content": (
                "For 99214, the clinician must document either moderate medical decision making "
                "or at least 30 minutes of total time on the date of the encounter."
            ),
            "priority_weight": 10.0,
            "guideline_type": "em_coding",
            "similarity": 0.85,
        },
        {
            "id": "chunk-2",
            "source": SOURCE_AMA_2021,
            "section": "Medical Decision Making",
            "page": 15,
            "content": (
                "Moderate MDM requires two of the following: multiple chronic conditions, "
                "prescription drug management, or review of test results."
            ),
            "priority_weight": 10.0,
            "guideline_type": "em_coding",
            "similarity": 0.79,
        },
    ]


@pytest.fixture
def low_confidence_chunks() -> list[dict]:
    return [
        {
            "id": "chunk-low",
            "source": SOURCE_AMA_2021,
            "section": "General",
            "page": 1,
            "content": "Introduction to evaluation and management coding.",
            "priority_weight": 1.0,
            "guideline_type": "em_coding",
            "similarity": 0.50,
        }
    ]


@pytest.fixture
def mock_supabase_client():
    client = AsyncMock()
    table_mock = MagicMock()
    rpc_mock = MagicMock()

    client.table.return_value = table_mock
    table_mock.select.return_value = table_mock
    table_mock.eq.return_value = table_mock
    table_mock.limit.return_value = table_mock
    table_mock.insert.return_value = table_mock
    table_mock.execute = AsyncMock(return_value=MagicMock(data=[]))

    client.rpc.return_value = rpc_mock
    rpc_mock.execute = AsyncMock(return_value=MagicMock(data=[]))

    return client

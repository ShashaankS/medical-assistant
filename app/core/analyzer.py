from app.constants import (
    GUIDELINE_TYPE_EM,
    NOT_ENOUGH_INFO_RESPONSE,
)
from app.core.guardrails import check_ama_precedence, check_retrieval_confidence
from app.core.retriever import retrieve
from app.core.synthesizer import synthesize
from app.db.client import get_client
from app.models.schemas import EncounterAnalysisResponse, EncounterInput


def _detect_documentation_gaps(encounter: EncounterInput) -> list[str]:
    gaps = []
    doc = encounter.documentation

    hpi_word_count = len(doc.HPI.split("."))
    if hpi_word_count < 4:
        gaps.append("HPI lacks sufficient detail (minimum 4 elements required)")

    assessment_lower = doc.assessment.lower()
    if not any(kw in assessment_lower for kw in ("risk", "complexity", "decision")):
        gaps.append("Assessment lacks explicit medical decision-making complexity")

    exam_words = len(doc.exam.split())
    if not doc.exam.strip() or exam_words < 20:
        gaps.append("Physical examination documentation is insufficient")

    if not encounter.diagnoses:
        gaps.append("No diagnoses documented")

    return gaps


def _score_denial_risk(gaps: list[str]) -> str:
    count = len(gaps)
    if count == 0:
        return "low"
    if count <= 2:
        return "moderate"
    return "high"


def _determine_code_supported(denial_risk: str) -> bool | None:
    if denial_risk == "low":
        return True
    if denial_risk == "high":
        return False
    return None


async def analyze_encounter(encounter: EncounterInput) -> EncounterAnalysisResponse:
    query = " ".join([
        encounter.billed_code,
        encounter.chief_complaint,
        *encounter.diagnoses,
    ])

    chunks = await retrieve(query, guideline_type=GUIDELINE_TYPE_EM)
    chunks = check_ama_precedence(chunks, query)

    if not check_retrieval_confidence(chunks):
        return EncounterAnalysisResponse(
            code_supported=None,
            documentation_gaps=[],
            denial_risk="unknown",
            answer=NOT_ENOUGH_INFO_RESPONSE,
            citation=None,
            confidence=0.0,
        )

    gaps = _detect_documentation_gaps(encounter)
    denial_risk = _score_denial_risk(gaps)
    code_supported = _determine_code_supported(denial_risk)

    synthesis = await synthesize(question=query, chunks=chunks, context_type="encounter")

    top_similarity = max((c.get("similarity", 0.0) for c in chunks), default=0.0)

    try:
        client = await get_client()
        await client.table("query_log").insert({
            "query_type": "encounter",
            "input_hash": str(hash(query)),
            "response": {"answer": synthesis["answer"], "denial_risk": denial_risk},
            "citations": synthesis["citation"],
        }).execute()
    except Exception:
        pass

    citation_data = synthesis.get("citation")
    from app.models.schemas import CitationModel
    citation = CitationModel(**citation_data) if citation_data else None

    return EncounterAnalysisResponse(
        code_supported=code_supported,
        documentation_gaps=gaps,
        denial_risk=denial_risk,
        answer=synthesis["answer"],
        citation=citation,
        confidence=round(top_similarity, 4),
    )

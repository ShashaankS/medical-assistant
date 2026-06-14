from fastapi import APIRouter

from app.constants import NOT_ENOUGH_INFO_RESPONSE
from app.core.guardrails import check_ama_precedence, check_retrieval_confidence
from app.core.retriever import retrieve
from app.core.synthesizer import synthesize
from app.db.client import get_client
from app.models.schemas import CitationModel, QuestionInput, QuestionResponse

router = APIRouter()


@router.post("/ask", response_model=QuestionResponse)
async def ask_question(body: QuestionInput) -> QuestionResponse:
    question = body.question

    chunks = await retrieve(question, guideline_type=body.guideline_type)
    chunks = check_ama_precedence(chunks, question)

    if not check_retrieval_confidence(chunks):
        return QuestionResponse(
            answer=NOT_ENOUGH_INFO_RESPONSE,
            citation=None,
            confidence=0.0,
        )

    synthesis = await synthesize(question, chunks)

    top_similarity = max((c.get("similarity", 0.0) for c in chunks), default=0.0)

    try:
        client = await get_client()
        await client.table("query_log").insert({
            "query_type": "question",
            "input_hash": str(hash(question)),
            "response": {"answer": synthesis["answer"]},
            "citations": synthesis["citation"],
        }).execute()
    except Exception:
        pass

    citation_data = synthesis.get("citation")
    citation = CitationModel(**citation_data) if citation_data else None

    return QuestionResponse(
        answer=synthesis["answer"],
        citation=citation,
        confidence=round(top_similarity, 4),
    )

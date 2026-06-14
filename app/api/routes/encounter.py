from fastapi import APIRouter

from app.core.analyzer import analyze_encounter
from app.models.schemas import EncounterAnalysisResponse, EncounterInput

router = APIRouter()


@router.post("/analyze-encounter", response_model=EncounterAnalysisResponse)
async def analyze_encounter_route(encounter: EncounterInput) -> EncounterAnalysisResponse:
    return await analyze_encounter(encounter)

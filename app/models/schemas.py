from typing import Literal
from pydantic import BaseModel


class DocumentationFields(BaseModel):
    HPI: str
    exam: str
    assessment: str


class EncounterInput(BaseModel):
    visit_type: str
    chief_complaint: str
    diagnoses: list[str]
    procedures: list[str]
    documentation: DocumentationFields
    billed_code: str


class CitationModel(BaseModel):
    source: str
    section: str
    page: int


class EncounterAnalysisResponse(BaseModel):
    code_supported: bool | None
    documentation_gaps: list[str]
    denial_risk: Literal["low", "moderate", "high", "unknown"]
    answer: str
    citation: CitationModel | None
    confidence: float


class QuestionInput(BaseModel):
    question: str
    guideline_type: str | None = None


class QuestionResponse(BaseModel):
    answer: str
    citation: CitationModel | None
    confidence: float


class HealthResponse(BaseModel):
    status: str
    model: str
    embedding_model: str


class IngestResponse(BaseModel):
    status: str
    chunks_inserted: int
    documents_processed: int

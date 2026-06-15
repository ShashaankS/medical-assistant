import logging
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response

load_dotenv()

from app.api.routes import encounter, ingest, question
from app.constants import GEMINI_CHAT_MODEL, HF_EMBEDDING_MODEL
from app.core.gemini_client import get_gemini_client
from app.db.client import close_client, get_client
from app.ingestion.embedder import get_embedding_model
from app.models.schemas import HealthResponse

logger = logging.getLogger("medical_assistant")
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_embedding_model()
    get_gemini_client()
    await get_client()
    logger.info("Startup complete — Supabase connected, embedding model loaded, Gemini configured")
    yield
    await close_client()
    logger.info("Shutdown complete")


app = FastAPI(
    title="Medical Necessity Assistant",
    description="Clinical AI platform for UAE healthcare providers",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    start = time.time()
    response: Response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000)
    logger.info(
        "%s %s → %s (%dms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


app.include_router(encounter.router, prefix="/v1")
app.include_router(question.router, prefix="/v1")
app.include_router(ingest.router, prefix="/v1")


@app.get("/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model=GEMINI_CHAT_MODEL,
        embedding_model=HF_EMBEDDING_MODEL,
    )

"""
Production REST API for Automated Content Moderation.
All endpoints are served by the shared hybrid pipeline (ML model + rule layer + context guards)
defined in src/moderation.py, so the API, the web UI and the Telegram bot always agree.

Endpoints:
  GET  /health            readiness probe
  POST /predict           single message  (backwards compatible + categories/reasons)
  POST /predict/batch     up to 100 messages
  POST /moderate          full verdict incl. policy action, evidence spans, token attribution
"""
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.moderation import ModerationPipeline, Verdict, decide_action


class State:
    pipeline: Optional[ModerationPipeline] = None
    start_time: float = 0.0


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.start_time = time.time()
    state.pipeline = ModerationPipeline()  # loads + warms model, vectorizer, preprocessor
    print(f"[API] Ready: {state.pipeline.model_name}")
    yield
    print("[API] Shutting down.")


app = FastAPI(
    title="Automated Content Moderation API",
    description="Hybrid ML + rules moderation for Normal / Toxic / Spam (English and Russian).",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000,
                      examples=["Honestly, you are not smart enough to understand this."])
    threshold: float = Field(0.8, ge=0.5, le=0.99, description="Confidence needed for automatic removal.")
    context: List[str] = Field(default_factory=list, max_length=5,
                               description="Earlier messages by the same author (oldest first) to catch split insults.")

    @field_validator("text")
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Input text must not be empty or whitespace only.")
        return v


class BatchPredictionRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100)
    threshold: float = Field(0.8, ge=0.5, le=0.99)


class PredictionResponse(BaseModel):
    text: str
    label: str
    confidence: float
    probabilities: Dict[str, float]
    is_flagged: bool
    latency_ms: float
    categories: List[str] = []
    severity: str = "none"
    reasons: List[str] = []
    cleaned_text: str = ""
    action: str = "ALLOW"


class ModerationResponse(PredictionResponse):
    language: str = "en"
    flags: List[str] = []
    model_blind: bool = False
    model_probabilities: Dict[str, float] = {}
    evidence: List[Dict[str, Any]] = []
    guards: List[str] = []
    top_tokens: List[Dict[str, Any]] = []
    normalized_text: str = ""
    action_reason: str = ""


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: List[PredictionResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    target_classes: List[str]
    features_dimension: int
    uptime_seconds: float


def _pipe() -> ModerationPipeline:
    if state.pipeline is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model service is unavailable.")
    return state.pipeline


def _basic(v: Verdict, threshold: float) -> Dict[str, Any]:
    action, _ = decide_action(v, threshold)
    return dict(text=v.text, label=v.label, confidence=v.confidence, probabilities=v.probabilities,
                is_flagged=v.is_flagged, latency_ms=v.latency_ms, categories=v.categories,
                severity=v.severity, reasons=v.reasons, cleaned_text=v.cleaned_text, action=action)


@app.get("/", tags=["System"])
async def root() -> Dict[str, Any]:
    return {"service": "Automated Content Moderation API", "status": "online", "version": "2.0.0",
            "documentation_url": "/docs", "health_check_url": "/health"}


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    pipe = _pipe()
    return HealthResponse(
        status="healthy", model_loaded=True, model_name=pipe.model_name,
        target_classes=["Normal", "Spam", "Toxic"],
        features_dimension=len(pipe.vectorizer.vocabulary_),
        uptime_seconds=round(time.time() - state.start_time, 2))


@app.post("/predict", response_model=PredictionResponse, tags=["Moderation"])
async def predict_single(payload: PredictionRequest) -> PredictionResponse:
    v = _pipe().analyze(payload.text, context=payload.context)
    return PredictionResponse(**_basic(v, payload.threshold))


@app.post("/moderate", response_model=ModerationResponse, tags=["Moderation"])
async def moderate(payload: PredictionRequest) -> ModerationResponse:
    v = _pipe().analyze(payload.text, context=payload.context)
    action, why = decide_action(v, payload.threshold)
    data = _basic(v, payload.threshold)
    data.update(language=v.language, flags=v.flags, model_blind=v.model_blind,
                model_probabilities=v.model_probabilities, evidence=v.evidence, guards=v.guards,
                top_tokens=v.top_tokens, normalized_text=v.normalized_text, action_reason=why)
    return ModerationResponse(**data)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Moderation"])
async def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    t0 = time.perf_counter()
    verdicts = _pipe().analyze_batch(payload.texts)
    preds = [PredictionResponse(**_basic(v, payload.threshold)) for v in verdicts]
    return BatchPredictionResponse(count=len(preds), predictions=preds,
                                   total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=True)

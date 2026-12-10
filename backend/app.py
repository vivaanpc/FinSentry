"""FastAPI inference service for FinSentry Real-Time Financial Fraud & Risk Scorer."""

from __future__ import annotations

import io
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from backend.predict import get_model_metadata, load_artifacts, predict_batch, predict_transaction, warmup_model
from backend.preprocess import RAW_FEATURE_COLUMNS
from backend.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    TransactionInput,
)

MAX_BATCH_SIZE = 500


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-load and warm up XGBoost + SHAP TreeExplainer on server startup."""
    try:
        warmup_model()
    except FileNotFoundError:
        # Allow /health to report model_loaded=False if artifacts aren't trained yet
        pass
    yield


app = FastAPI(
    title="FinSentry Fraud & Risk Scorer API",
    description="Real-time XGBoost + SHAP fraud detection and explainability service.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_loaded():
    try:
        return load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/", tags=["Service"])
def root() -> dict:
    """Service overview and discovery links."""
    return {
        "service": "FinSentry: Real-Time Financial Fraud & Risk Scorer",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
        "endpoints": {
            "predict_single": "POST /predict",
            "predict_batch": "POST /predict/batch",
            "predict_batch_csv": "POST /predict/batch-csv",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["Service"])
def health() -> HealthResponse:
    """Operational readiness check."""
    try:
        arts = load_artifacts()
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_version=str(arts.metadata.get("model_version", "1.0.0")),
            optimal_threshold=float(arts.metadata.get("optimal_threshold")),
        )
    except FileNotFoundError:
        return HealthResponse(status="degraded", model_loaded=False)


@app.get("/metrics", tags=["Model"])
def metrics() -> dict:
    """Return model metadata, optimal threshold, and held-out test evaluation metrics."""
    _ensure_loaded()
    return get_model_metadata()


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_single(transaction: TransactionInput) -> PredictionResponse:
    """Score a single transaction and return SHAP-based top risk factors."""
    arts = _ensure_loaded()
    result = predict_transaction(transaction.model_dump(), artifacts=arts)
    return PredictionResponse(**result)


def _score_records(records: list[dict]) -> BatchPredictionResponse:
    arts = _ensure_loaded()
    t0 = time.perf_counter()
    preds = predict_batch(records, artifacts=arts)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    flagged = sum(1 for p in preds if p["is_fraud"])
    avg_score = round(sum(p["risk_score"] for p in preds) / len(preds), 2)
    return BatchPredictionResponse(
        total=len(preds),
        flagged_count=flagged,
        avg_risk_score=avg_score,
        processing_time_ms=elapsed_ms,
        predictions=[PredictionResponse(**p) for p in preds],
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch_json(
    payload: Union[list[TransactionInput], BatchPredictionRequest],
) -> BatchPredictionResponse:
    """Score a JSON array (or wrapped object) of up to 500 transactions."""
    items = payload if isinstance(payload, list) else payload.transactions
    if not items:
        raise HTTPException(status_code=422, detail="Transaction batch cannot be empty.")
    if len(items) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=422,
            detail=f"Batch size {len(items)} exceeds maximum allowed {MAX_BATCH_SIZE}.",
        )
    records = [tx.model_dump() for tx in items]
    return _score_records(records)


@app.post("/predict/batch-csv", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch_csv(file: UploadFile = File(...)) -> BatchPredictionResponse:
    """Upload a CSV of up to 500 transactions and return aggregate + per-row scores."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid CSV format: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=422, detail="Uploaded CSV contains no rows.")
    if len(df) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=422,
            detail=f"CSV contains {len(df)} rows, exceeding maximum of {MAX_BATCH_SIZE}.",
        )

    missing_cols = [c for c in RAW_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"CSV missing required columns: {missing_cols}",
        )

    validated_records: list[dict] = []
    for row_idx, row in enumerate(df[RAW_FEATURE_COLUMNS].to_dict(orient="records"), start=1):
        try:
            validated_records.append(TransactionInput(**row).model_dump())
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Validation error on CSV row {row_idx}: {exc.errors()}",
            ) from exc

    return _score_records(validated_records)


if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="0.0.0.0", port=7860, reload=False)

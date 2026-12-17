from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .calibration import apply_calibrator
from .decision_engine import make_decisions
from .local_explanations import explain_predictions
from .ood import detect_ood


ARTIFACT_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "logistic_regression_sigmoid_calibrated.joblib"
)

artifact = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global artifact

    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {ARTIFACT_PATH}"
        )

    artifact = joblib.load(ARTIFACT_PATH)
    yield
    artifact = None


app = FastAPI(
    title="IMDX TransferGuard API",
    description="Early warning system for data transfer failures",
    version="1.0.0",
    lifespan=lifespan,
)


class JobInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)

    tenant_id: str = Field(min_length=1)
    file_type: str = Field(min_length=1)
    protocol: str = Field(min_length=1)
    source: str = Field(min_length=1)
    region: str = Field(min_length=1)

    size_mb: float = Field(ge=0, allow_inf_nan=False)
    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    concurrent_jobs: int = Field(ge=0)
    queue_depth: int = Field(ge=0)
    dest_latency_ms: float = Field(ge=0, allow_inf_nan=False)
    chunk_size_mb: float = Field(gt=0, allow_inf_nan=False)
    quota_warning: int = Field(ge=0, le=1)


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jobs: list[JobInput] = Field(min_length=1, max_length=10000)


class FeatureReason(BaseModel):
    feature: str
    contribution_log_odds: float
    effect: str


class PredictionResult(BaseModel):
    job_id: str
    p_fail: float
    decision: int
    decision_label: str
    reasons: list[FeatureReason]
    model_version: str
    is_ood: bool


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResult]
    total_jobs: int


def predict_jobs(jobs: list[JobInput]) -> list[dict]:
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded",
        )

    feature_columns = artifact["feature_columns"]

    records = [
        job.model_dump(exclude={"job_id"})
        for job in jobs
    ]

    X = pd.DataFrame(records, columns=feature_columns)

    try:
        ood_flags = detect_ood(
            X,
            artifact["ood_reference"],
        ).tolist()

        raw_probabilities = (
            artifact["model"].predict_proba(X)[:, 1]
        )

        calibrated_probabilities = apply_calibrator(
            artifact["calibration_method"],
            artifact["calibrator"],
            raw_probabilities,
        )

        decisions = make_decisions(
            calibrated_probabilities,
            ood_flags,
        )

        reasons = explain_predictions(
            artifact["model"],
            X,
            artifact["explanation_baseline"],
            artifact["transformed_feature_names"],
            feature_columns,
            top_n=3,
        )

    except (ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    labels = {
        1: "ALERT",
        0: "NO_ALERT",
        -1: "REVIEW",
    }

    model_version = artifact["model_version"]

    results = []

    for job, probability, decision, is_ood, explanation in zip(
        jobs,
        calibrated_probabilities,
        decisions,
        ood_flags,
        reasons,
    ):
        results.append({
            "job_id": job.job_id,
            "p_fail": round(float(probability), 6),
            "decision": int(decision),
            "decision_label": labels[decision],
            "reasons": explanation,
            "model_version": model_version,
            "is_ood": bool(is_ood),
        })

    return results


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": artifact is not None,
    }


@app.post("/predict", response_model=PredictionResult)
def predict(job: JobInput):
    return predict_jobs([job])[0]


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(request: BatchPredictionRequest):
    predictions = predict_jobs(request.jobs)

    return {
        "predictions": predictions,
        "total_jobs": len(predictions),
    }

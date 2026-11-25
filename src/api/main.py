"""FastAPI REST API exposing /train, /predict, and /drift endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import PipelineConfig, get_config
from src.drift_pipeline import DriftReportResult, run_drift_pipeline
from src.predict_pipeline import PredictionRecord, run_prediction_pipeline
from src.train_pipeline import TrainingSummary, run_training_pipeline

app = FastAPI(
    title="Real Estate Sale Price MLSECOps API",
    version="1.0.0",
    description="REST API for training, predicting house sale prices, and monitoring drift.",
)


class HouseRecordInput(BaseModel):
    """Schema for a single house sales prediction request."""

    house_id: int = Field(default=1, ge=0)
    city: str = Field(default="Unknown")
    sale_date: str = Field(default="2023-01-01")
    months_listed: float = Field(default=0.0, ge=0.0)
    bedrooms: int = Field(default=1, ge=0)
    house_type: str = Field(default="Detached")
    area: float = Field(default=0.0, ge=0.0)


class PredictRequest(BaseModel):
    """Batch prediction request payload."""

    records: list[HouseRecordInput] = Field(min_length=1)


class PredictResponseItem(BaseModel):
    """Prediction result for a single record."""

    house_id: int
    predicted_sale_price: float
    model_type: str
    model_version: str


class PredictResponse(BaseModel):
    """Response wrapper for /predict."""

    predictions: list[PredictResponseItem]
    logged_count: int


class TrainRequest(BaseModel):
    """Optional parameters for triggering model training."""

    n_estimators: int = Field(default=300, ge=10, le=2000)
    max_depth: int = Field(default=6, ge=1, le=20)
    learning_rate: float = Field(default=0.05, gt=0.0, le=1.0)
    force_promote: bool = Field(default=False)


class TrainResponse(BaseModel):
    """Response summary for /train."""

    run_id: str
    model_type: str
    rmse: float
    mae: float
    r2: float
    registered_version: str | None
    promoted: bool
    reason: str
    processed_rows: int


def _active_config() -> PipelineConfig:
    """Resolve active pipeline configuration."""
    return get_config()


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/train", response_model=TrainResponse)
def train_endpoint(payload: TrainRequest | None = None) -> TrainResponse:
    """Trigger model training, MLflow logging/registry, and promotion checks."""
    req = payload if payload is not None else TrainRequest()
    cfg = _active_config()
    summary: TrainingSummary = run_training_pipeline(
        config=cfg,
        n_estimators=req.n_estimators,
        max_depth=req.max_depth,
        learning_rate=req.learning_rate,
        force_promote=req.force_promote,
        trigger_reason="api_train_endpoint",
    )
    return TrainResponse(
        run_id=summary.run_id,
        model_type=summary.model_type,
        rmse=summary.rmse,
        mae=summary.mae,
        r2=summary.r2,
        registered_version=summary.registered_version,
        promoted=summary.promoted,
        reason=summary.reason,
        processed_rows=summary.processed_rows,
    )


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(payload: PredictRequest) -> PredictResponse:
    """Predict sale prices, log requests/predictions, and record MLflow artifacts."""
    cfg = _active_config()
    raw_records: list[dict[str, Any]] = [item.model_dump() for item in payload.records]
    records: list[PredictionRecord] = run_prediction_pipeline(
        config=cfg,
        records=raw_records,
        log_mlflow_artifact=True,
    )
    items = [
        PredictResponseItem(
            house_id=rec.house_id,
            predicted_sale_price=rec.predicted_sale_price,
            model_type=rec.model_type,
            model_version=rec.model_version,
        )
        for rec in records
    ]
    return PredictResponse(predictions=items, logged_count=len(items))


@app.post("/drift")
def drift_endpoint(auto_retrain: bool = True) -> dict[str, Any]:
    """Generate EvidentlyAI drift report and optionally trigger retraining."""
    cfg = _active_config()
    result: DriftReportResult = run_drift_pipeline(
        config=cfg,
        auto_retrain=auto_retrain,
        log_mlflow_artifact=True,
    )
    return {
        "generated_at": result.generated_at,
        "reference_rows": result.reference_rows,
        "current_rows": result.current_rows,
        "drifted_columns": result.drifted_columns,
        "drift_share": result.drift_share,
        "drift_detected": result.drift_detected,
        "retrained": result.retrained,
        "report_html_path": result.report_html_path,
        "summary_json_path": result.summary_json_path,
    }

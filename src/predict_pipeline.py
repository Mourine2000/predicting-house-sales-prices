"""Inference, request/prediction logging, and MLflow artifact pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import tempfile
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.data_pipeline import DEFAULT_HOUSE_TYPE, DEFAULT_SALE_DATE, build_feature_matrix
from src.train_pipeline import ModelBundle, run_training_pipeline


@dataclass(frozen=True)
class PredictionRecord:
    """Single house sale prediction output."""

    house_id: int
    predicted_sale_price: float
    model_type: str
    model_version: str


def _load_bundle_from_run(run_id: str) -> ModelBundle | None:
    """Download and unpickle ModelBundle from a given MLflow run."""
    client = MlflowClient()
    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            local_path = client.download_artifacts(
                run_id=run_id,
                path="model_artifacts/model_bundle.pkl",
                dst_path=tmp_dir,
            )
        except Exception:
            return None
        bundle_file = Path(local_path)
        if not bundle_file.exists():
            return None
        with bundle_file.open("rb") as f_in:
            loaded = pickle.load(f_in)
        if isinstance(loaded, ModelBundle):
            return loaded
    return None


def load_active_model(config: PipelineConfig) -> tuple[ModelBundle, str]:
    """Load latest registered MLflow model bundle, training first if none exists."""
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.experiment_name)
    client = MlflowClient()

    try:
        versions = client.search_model_versions(f"name='{config.registered_model_name}'")
    except Exception:
        versions = []

    if versions:
        sorted_versions = sorted(
            versions,
            key=lambda v: int(v.version) if str(v.version).isdigit() else 0,
            reverse=True,
        )
        for ver in sorted_versions:
            if ver.run_id:
                bundle = _load_bundle_from_run(ver.run_id)
                if bundle is not None:
                    return bundle, str(ver.version)

    summary = run_training_pipeline(
        config=config,
        trigger_reason="auto_train_missing_registered_model",
    )
    bundle = _load_bundle_from_run(summary.run_id)
    if bundle is not None:
        return bundle, summary.registered_version or "1"

    raise RuntimeError("Unable to load or train an active model bundle.")


def _normalize_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Normalize incoming JSON/dict house records into a DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=pd.Index(["house_id", "city", "sale_date", "months_listed", "bedrooms", "house_type", "area"])
        )
    df = pd.DataFrame(records)
    if "house_id" not in df.columns:
        df["house_id"] = list(range(1, len(df) + 1))
    if "city" not in df.columns:
        df["city"] = "Unknown"
    if "sale_date" not in df.columns:
        df["sale_date"] = DEFAULT_SALE_DATE
    if "months_listed" not in df.columns:
        df["months_listed"] = 0.0
    if "bedrooms" not in df.columns:
        df["bedrooms"] = 1
    if "house_type" not in df.columns:
        df["house_type"] = DEFAULT_HOUSE_TYPE
    if "area" not in df.columns:
        df["area"] = 0.0
    return df


def _log_predictions_to_disk(
    log_path: Path,
    normalized_df: pd.DataFrame,
    predictions: np.ndarray,
    model_type: str,
    model_version: str,
) -> list[dict[str, Any]]:
    """Append incoming requests and predictions to JSONL log for drift monitoring."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    entries: list[dict[str, Any]] = []

    with log_path.open("a", encoding="utf-8") as f_out:
        for idx, row in normalized_df.iterrows():
            pred_val = round(float(predictions[int(str(idx)) if not isinstance(idx, int) else idx]), 2)
            entry: dict[str, Any] = {
                "timestamp": timestamp,
                "house_id": int(row["house_id"]),
                "city": str(row["city"]),
                "sale_date": str(row["sale_date"]),
                "months_listed": float(row["months_listed"]),
                "bedrooms": int(row["bedrooms"]),
                "house_type": str(row["house_type"]),
                "area": float(row["area"]),
                "predicted_sale_price": pred_val,
                "model_type": model_type,
                "model_version": model_version,
            }
            entries.append(entry)
            f_out.write(json.dumps(entry) + "\n")

    return entries


def _log_prediction_artifacts_mlflow(
    config: PipelineConfig,
    entries: list[dict[str, Any]],
    model_type: str,
    model_version: str,
) -> None:
    """Log batch prediction artifacts and metrics to MLflow."""
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.experiment_name)
    with mlflow.start_run(run_name="predict_batch"):
        mlflow.log_params({"model_type": model_type, "model_version": model_version})
        mlflow.log_metric("prediction_count", float(len(entries)))
        with tempfile.TemporaryDirectory() as tmp_dir:
            batch_file = Path(tmp_dir) / "latest_predictions.json"
            batch_file.write_text(json.dumps(entries, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(batch_file), artifact_path="prediction_artifacts")


def run_prediction_pipeline(
    config: PipelineConfig,
    records: list[dict[str, Any]],
    log_mlflow_artifact: bool = True,
) -> list[PredictionRecord]:
    """Run batch prediction, log requests/predictions to disk, and optionally log to MLflow."""
    bundle, model_version = load_active_model(config)
    normalized_df = _normalize_records(records)
    x_features, _ = build_feature_matrix(normalized_df, fill_means=bundle.fill_means)
    x_ordered = x_features[bundle.feature_columns]

    raw_preds = bundle.model.predict(x_ordered)
    clipped_preds = np.clip(np.asarray(raw_preds, dtype=float), 0.0, None)

    logged_entries = _log_predictions_to_disk(
        log_path=config.prediction_log_path,
        normalized_df=normalized_df,
        predictions=clipped_preds,
        model_type=bundle.model_type,
        model_version=model_version,
    )

    if log_mlflow_artifact:
        _log_prediction_artifacts_mlflow(
            config=config,
            entries=logged_entries,
            model_type=bundle.model_type,
            model_version=model_version,
        )

    results: list[PredictionRecord] = []
    for item in logged_entries:
        results.append(
            PredictionRecord(
                house_id=int(item["house_id"]),
                predicted_sale_price=float(item["predicted_sale_price"]),
                model_type=str(item["model_type"]),
                model_version=str(item["model_version"]),
            )
        )
    return results

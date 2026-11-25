"""Unit and integration tests for data, training, inference, drift, and API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd

from src.api.main import app
from src.config import PipelineConfig
from src.data_pipeline import (
    FEATURE_COLUMNS,
    add_features,
    build_feature_matrix,
    clean_house_sales,
    count_missing_city,
    load_raw_data,
)
from src.drift_pipeline import load_logged_predictions, run_drift_pipeline
from src.predict_pipeline import run_prediction_pipeline
from src.train_pipeline import run_training_pipeline


def test_data_cleaning_and_features(test_config: PipelineConfig) -> None:
    """Verify raw loading, missing city counting, cleaning, and feature generation."""
    raw_df = load_raw_data(test_config.raw_data_path)
    missing_cities = count_missing_city(raw_df)
    assert missing_cities >= 1

    cleaned = clean_house_sales(raw_df)
    assert not cleaned.empty
    assert cleaned["sale_price"].isna().sum() == 0
    assert "Unknown" in set(cleaned["city"])

    featured = add_features(cleaned)
    for col in ["year", "month", "day_of_year", "area_per_bedroom", "city_code", "house_type_code"]:
        assert col in featured.columns

    x_mat, means = build_feature_matrix(featured)
    assert list(x_mat.columns) == FEATURE_COLUMNS
    assert len(means) == len(FEATURE_COLUMNS)


def test_training_degradation_guard_and_prediction(test_config: PipelineConfig) -> None:
    """Verify training, MLflow registration, degradation guard, and prediction logging."""
    first_run = run_training_pipeline(
        config=test_config,
        n_estimators=20,
        max_depth=3,
        learning_rate=0.1,
        trigger_reason="initial_test_train",
    )
    assert first_run.run_id
    assert first_run.promoted is True
    assert first_run.registered_version is not None

    # Tight degradation threshold triggers guard branch when candidate RMSE exceeds limit
    strict_cfg = PipelineConfig(
        project_root=test_config.project_root,
        raw_data_path=test_config.raw_data_path,
        processed_data_path=test_config.processed_data_path,
        logs_dir=test_config.logs_dir,
        reports_dir=test_config.reports_dir,
        mlflow_tracking_uri=test_config.mlflow_tracking_uri,
        experiment_name=test_config.experiment_name,
        registered_model_name=test_config.registered_model_name,
        rmse_degradation_ratio=0.01,
        drift_share_threshold=0.30,
    )
    guarded_run = run_training_pipeline(
        config=strict_cfg,
        n_estimators=10,
        max_depth=2,
        learning_rate=0.05,
        trigger_reason="guard_check",
    )
    assert guarded_run.promoted is False

    preds = run_prediction_pipeline(
        config=test_config,
        records=[
            {
                "house_id": 101,
                "city": "Silvertown",
                "sale_date": "2023-05-01",
                "months_listed": 2.0,
                "bedrooms": 3,
                "house_type": "Detached",
                "area": 130.0,
            }
        ],
        log_mlflow_artifact=True,
    )
    assert len(preds) == 1
    assert preds[0].predicted_sale_price >= 0.0

    logged_df = load_logged_predictions(test_config.prediction_log_path)
    assert not logged_df.empty
    assert int(logged_df.iloc[-1]["house_id"]) == 101


def test_drift_pipeline_and_auto_retrain(test_config: PipelineConfig) -> None:
    """Verify drift evaluation and automatic retraining on high drift share."""
    run_training_pipeline(config=test_config, n_estimators=15, max_depth=3, learning_rate=0.1)

    # Create heavily shifted prediction log to trigger drift and auto-retrain
    shifted_rows: list[dict[str, Any]] = []
    for i in range(15):
        shifted_rows.append(
            {
                "timestamp": "2026-11-25T00:00:00+00:00",
                "house_id": 500 + i,
                "city": "Poppleton",
                "sale_date": "2026-11-01",
                "months_listed": 45.0,
                "bedrooms": 12,
                "house_type": "Terraced",
                "area": 950.0,
                "predicted_sale_price": 2500000.0,
                "model_type": "GradientBoostingRegressor",
                "model_version": "1",
            }
        )
    test_config.prediction_log_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(shifted_rows).to_json(
        test_config.prediction_log_path,
        orient="records",
        lines=True,
    )

    low_thresh_cfg = PipelineConfig(
        project_root=test_config.project_root,
        raw_data_path=test_config.raw_data_path,
        processed_data_path=test_config.processed_data_path,
        logs_dir=test_config.logs_dir,
        reports_dir=test_config.reports_dir,
        mlflow_tracking_uri=test_config.mlflow_tracking_uri,
        experiment_name=test_config.experiment_name,
        registered_model_name=test_config.registered_model_name,
        rmse_degradation_ratio=1.10,
        drift_share_threshold=0.05,
    )

    drift_res = run_drift_pipeline(
        config=low_thresh_cfg,
        auto_retrain=True,
        log_mlflow_artifact=True,
    )
    assert Path(drift_res.report_html_path).exists()
    assert Path(drift_res.summary_json_path).exists()
    if drift_res.drift_detected:
        assert drift_res.retrained is True
        assert drift_res.retrain_summary is not None


def test_fastapi_endpoints(test_config: PipelineConfig) -> None:
    """Verify /health, /train, /predict, and /drift FastAPI endpoints."""
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    train_resp = client.post(
        "/train",
        json={"n_estimators": 15, "max_depth": 3, "learning_rate": 0.1, "force_promote": True},
    )
    assert train_resp.status_code == 200
    assert train_resp.json()["run_id"]

    predict_resp = client.post(
        "/predict",
        json={
            "records": [
                {
                    "house_id": 202,
                    "city": "Riverford",
                    "sale_date": "2023-07-10",
                    "months_listed": 1.5,
                    "bedrooms": 4,
                    "house_type": "Detached",
                    "area": 165.0,
                }
            ]
        },
    )
    assert predict_resp.status_code == 200
    assert predict_resp.json()["logged_count"] == 1

    drift_resp = client.post("/drift?auto_retrain=false")
    assert drift_resp.status_code == 200
    assert "drift_share" in drift_resp.json()

"""Thin Airflow DAG orchestrating training, prediction, and EvidentlyAI drift checks."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from airflow import DAG  # type: ignore[import-not-found]
from airflow.operators.python import PythonOperator  # type: ignore[import-not-found]

from src.config import get_config
from src.drift_pipeline import run_drift_pipeline
from src.predict_pipeline import run_prediction_pipeline
from src.train_pipeline import run_training_pipeline


def _train_task() -> None:
    """Invoke training pipeline from src."""
    cfg = get_config()
    run_training_pipeline(config=cfg, trigger_reason="airflow_scheduled_train")


def _predict_sample_task() -> None:
    """Invoke sample prediction pipeline from src."""
    cfg = get_config()
    sample: list[dict[str, Any]] = [
        {
            "house_id": 99901,
            "city": "Silvertown",
            "sale_date": "2023-05-15",
            "months_listed": 2.5,
            "bedrooms": 3,
            "house_type": "Detached",
            "area": 120.0,
        }
    ]
    run_prediction_pipeline(config=cfg, records=sample, log_mlflow_artifact=True)


def _drift_task() -> None:
    """Invoke EvidentlyAI drift check and auto-retrain trigger from src."""
    cfg = get_config()
    run_drift_pipeline(config=cfg, auto_retrain=True, log_mlflow_artifact=True)


with DAG(
    dag_id="house_sales_mlsecops_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["mlsecops", "real-estate", "drift"],
) as dag:
    train_op = PythonOperator(task_id="train_model", python_callable=_train_task)
    predict_op = PythonOperator(task_id="predict_sample", python_callable=_predict_sample_task)
    drift_op = PythonOperator(task_id="check_drift_and_retrain", python_callable=_drift_task)

    train_op >> predict_op >> drift_op

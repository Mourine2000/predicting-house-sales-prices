"""Training, MLflow tracking/registry, and automated safeguard pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import tempfile
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.config import PipelineConfig
from src.data_pipeline import (
    FEATURE_COLUMNS,
    build_feature_matrix,
    clean_house_sales,
    load_raw_data,
)


@dataclass(frozen=True)
class ModelBundle:
    """Serialized model artifact paired with feature imputation means."""

    model: Any
    fill_means: pd.Series
    feature_columns: list[str]
    model_type: str


@dataclass(frozen=True)
class TrainingSummary:
    """Summary returned after a training or auto-retrain run."""

    run_id: str
    model_type: str
    rmse: float
    mae: float
    r2: float
    registered_version: str | None
    promoted: bool
    reason: str
    processed_rows: int


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Compute RMSE, MAE, and R2 metrics."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(max(mse, 0.0)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    return round(rmse, 4), round(mae, 4), round(r2, 4)


def _predict_non_negative(model: Any, x_df: pd.DataFrame) -> np.ndarray:
    """Predict house sale prices clipped to non-negative values."""
    raw_preds = model.predict(x_df)
    arr = np.asarray(raw_preds, dtype=float)
    return np.clip(arr, 0.0, None)


def _get_latest_registered_rmse(client: MlflowClient, model_name: str) -> float | None:
    """Fetch RMSE from the latest registered model version if available."""
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
    except Exception:
        return None
    if not versions:
        return None
    sorted_versions = sorted(
        versions,
        key=lambda v: int(v.version) if str(v.version).isdigit() else 0,
        reverse=True,
    )
    for ver in sorted_versions:
        run_id = ver.run_id
        if not run_id:
            continue
        try:
            run = client.get_run(run_id)
            rmse_val = run.data.metrics.get("rmse")
            if rmse_val is not None:
                return float(rmse_val)
        except Exception:
            continue
    return None


def _log_model_and_artifacts(
    bundle: ModelBundle,
    metrics: dict[str, float],
    params: dict[str, Any],
    processed_path: Path,
    summary_payload: dict[str, Any],
    registered_model_name: str,
    should_register: bool,
) -> tuple[str, str | None]:
    """Log parameters, metrics, and artifacts to MLflow and optionally register model."""
    with mlflow.start_run(run_name=f"train_{bundle.model_type}") as run:
        run_id = run.info.run_id
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            bundle_path = tmp_path / "model_bundle.pkl"
            with bundle_path.open("wb") as f_out:
                pickle.dump(bundle, f_out)

            summary_path = tmp_path / "train_summary.json"
            summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

            mlflow.log_artifact(str(bundle_path), artifact_path="model_artifacts")
            mlflow.log_artifact(str(summary_path), artifact_path="train_artifacts")
            if processed_path.exists():
                mlflow.log_artifact(str(processed_path), artifact_path="data_artifacts")

            registered_version: str | None = None
            if should_register:
                client = MlflowClient()
                try:
                    client.create_registered_model(registered_model_name)
                except Exception:
                    pass
                artifact_source = f"{run.info.artifact_uri}/model_artifacts"
                mv = client.create_model_version(
                    name=registered_model_name,
                    source=artifact_source,
                    run_id=run_id,
                )
                registered_version = str(mv.version)
                client.set_registered_model_tag(
                    registered_model_name,
                    "active_model_type",
                    bundle.model_type,
                )
                client.set_registered_model_tag(
                    registered_model_name,
                    "active_run_id",
                    run_id,
                )

        return run_id, registered_version


def run_training_pipeline(
    config: PipelineConfig,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    force_promote: bool = False,
    trigger_reason: str = "manual_or_scheduled_train",
) -> TrainingSummary:
    """Train baseline & gradient boosting models, log to MLflow, and auto-promote/guard."""
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    raw_df = load_raw_data(config.raw_data_path)
    cleaned_df = clean_house_sales(raw_df)

    config.processed_data_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(config.processed_data_path, index=False)

    x_all, fill_means = build_feature_matrix(cleaned_df)
    y_all = cleaned_df["sale_price"].to_numpy(dtype=float)

    test_size = 0.2 if len(cleaned_df) >= 10 else 0.25
    split_out = train_test_split(
        x_all,
        y_all,
        test_size=test_size,
        random_state=42,
    )
    raw_x_train, raw_x_val, raw_y_train, raw_y_val = split_out
    col_index = pd.Index(FEATURE_COLUMNS)
    x_train = (
        raw_x_train.copy()
        if isinstance(raw_x_train, pd.DataFrame)
        else pd.DataFrame(raw_x_train, columns=col_index)
    )
    x_val = (
        raw_x_val.copy()
        if isinstance(raw_x_val, pd.DataFrame)
        else pd.DataFrame(raw_x_val, columns=col_index)
    )
    y_train = np.asarray(raw_y_train, dtype=float)
    y_val = np.asarray(raw_y_val, dtype=float)

    # 1. Baseline LinearRegression model (adapted from Task 4)
    baseline_model = LinearRegression()
    baseline_model.fit(x_train, y_train)
    base_preds = _predict_non_negative(baseline_model, x_val)
    base_rmse, base_mae, base_r2 = _compute_metrics(y_val, base_preds)

    # 2. GradientBoostingRegressor model (adapted from Task 5)
    gb_model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_samples_split=10,
        min_samples_leaf=4,
        subsample=0.8,
        random_state=42,
        loss="squared_error",
    )
    gb_model.fit(x_train, y_train)
    gb_preds = _predict_non_negative(gb_model, x_val)
    gb_rmse, gb_mae, gb_r2 = _compute_metrics(y_val, gb_preds)

    use_gb = gb_rmse <= base_rmse
    chosen_type = "GradientBoostingRegressor" if use_gb else "LinearRegression"
    chosen_estimator: Any = gb_model if use_gb else baseline_model
    chosen_rmse, chosen_mae, chosen_r2 = (
        (gb_rmse, gb_mae, gb_r2) if use_gb else (base_rmse, base_mae, base_r2)
    )

    client = MlflowClient()
    prev_best_rmse = _get_latest_registered_rmse(client, config.registered_model_name)

    should_promote = True
    decision_reason = trigger_reason
    if prev_best_rmse is not None and not force_promote:
        degradation_limit = prev_best_rmse * config.rmse_degradation_ratio
        if chosen_rmse > degradation_limit:
            should_promote = False
            decision_reason = (
                f"candidate_rmse_degraded ({chosen_rmse:.2f} > {degradation_limit:.2f}); "
                f"kept_previous_model"
            )
        elif chosen_rmse < prev_best_rmse:
            decision_reason = (
                f"{trigger_reason}; improved_rmse ({chosen_rmse:.2f} < {prev_best_rmse:.2f})"
            )

    bundle = ModelBundle(
        model=chosen_estimator,
        fill_means=fill_means,
        feature_columns=list(FEATURE_COLUMNS),
        model_type=chosen_type,
    )

    metrics_payload: dict[str, float] = {
        "rmse": chosen_rmse,
        "mae": chosen_mae,
        "r2": chosen_r2,
        "baseline_rmse": base_rmse,
        "gb_rmse": gb_rmse,
    }
    params_payload: dict[str, Any] = {
        "model_type": chosen_type,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "trigger_reason": decision_reason,
    }
    summary_payload: dict[str, Any] = {
        "model_type": chosen_type,
        "metrics": metrics_payload,
        "promoted": should_promote,
        "reason": decision_reason,
        "processed_rows": int(len(cleaned_df)),
    }

    run_id, reg_version = _log_model_and_artifacts(
        bundle=bundle,
        metrics=metrics_payload,
        params=params_payload,
        processed_path=config.processed_data_path,
        summary_payload=summary_payload,
        registered_model_name=config.registered_model_name,
        should_register=should_promote,
    )

    return TrainingSummary(
        run_id=run_id,
        model_type=chosen_type,
        rmse=chosen_rmse,
        mae=chosen_mae,
        r2=chosen_r2,
        registered_version=reg_version,
        promoted=should_promote,
        reason=decision_reason,
        processed_rows=int(len(cleaned_df)),
    )

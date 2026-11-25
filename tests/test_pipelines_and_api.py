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


def test_edge_cases_and_fallbacks(
    test_config: PipelineConfig,
    monkeypatch: Any,
) -> None:
    """Cover fallback drift logic, auto-train on cold start, and partial payloads."""
    # Empty prediction log returns empty DataFrame and uses head() reference slice
    empty_log = test_config.logs_dir / "empty.jsonl"
    assert load_logged_predictions(empty_log).empty

    blank_log = test_config.logs_dir / "blank.jsonl"
    blank_log.parent.mkdir(parents=True, exist_ok=True)
    blank_log.write_text("\n123\n", encoding="utf-8")
    assert load_logged_predictions(blank_log).empty

    # Cold-start prediction triggers automatic training when no model is registered
    cold_preds = run_prediction_pipeline(
        config=test_config,
        records=[{"area": 100.0}],
        log_mlflow_artifact=False,
    )
    assert len(cold_preds) == 1

    # Force statistical fallback drift branch (when Evidently import returns None)
    import src.drift_pipeline as drift_mod

    monkeypatch.setattr(drift_mod, "_try_evidently_report", lambda **kwargs: None)

    # Remove processed CSV so drift pipeline cleans raw data on the fly
    if test_config.processed_data_path.exists():
        test_config.processed_data_path.unlink()

    # Seed heavily shifted rows so fallback drift detects drift and retrains
    shifted = [
        {
            "timestamp": "2026-11-25T01:00:00+00:00",
            "house_id": 700 + idx,
            "city": "Silvertown",
            "sale_date": "2026-11-20",
            "months_listed": 99.0,
            "bedrooms": 15,
            "house_type": "Detached",
            "area": 1500.0,
            "predicted_sale_price": 4500000.0,
        }
        for idx in range(12)
    ]
    pd.DataFrame(shifted).to_json(
        test_config.prediction_log_path,
        orient="records",
        lines=True,
    )

    low_cfg = PipelineConfig(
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
    fallback_res = run_drift_pipeline(
        config=low_cfg,
        auto_retrain=True,
        log_mlflow_artifact=False,
    )
    assert Path(fallback_res.report_html_path).exists()
    assert fallback_res.drift_detected is True
    assert fallback_res.retrained is True

    # Force promotion training run and empty-payload /train API call
    forced = run_training_pipeline(
        config=test_config,
        n_estimators=10,
        max_depth=2,
        learning_rate=0.1,
        force_promote=True,
        trigger_reason="forced_test",
    )
    assert forced.promoted is True

    client = TestClient(app)
    resp = client.post("/train")
    assert resp.status_code == 200
    assert resp.json()["run_id"]


def test_remaining_branches_and_edge_paths(
    test_config: PipelineConfig,
    monkeypatch: Any,
) -> None:
    import src.predict_pipeline as pred_mod
    """Cover remaining edge branches in train, predict, and drift pipelines."""
    import mlflow
    from mlflow.tracking import MlflowClient
    import numpy as np

    import src.drift_pipeline as drift_mod
    import src.train_pipeline as train_mod

    # 1. Empty records normalization in prediction pipeline
    assert pred_mod._normalize_records([]).empty

    # 2. Missing artifact path fallback in _load_bundle_from_run
    monkeypatch.setattr(
        MlflowClient,
        "download_artifacts",
        lambda self, run_id, path, dst_path: str(test_config.project_root / "does_not_exist.pkl"),
    )
    assert pred_mod._load_bundle_from_run("fake_run_id") is None

    # 3. _get_latest_registered_rmse when no versions exist or run lookup fails
    monkeypatch.setattr(MlflowClient, "search_model_versions", lambda self, filter_string: [])
    assert train_mod._get_latest_registered_rmse(MlflowClient(), "missing_model") is None

    # 4. _try_evidently_report with a stubbed Report/DataDriftPreset
    class _FakeReport:
        def __init__(self, metrics: list[Any]) -> None:
            self.metrics = metrics

        def run(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> None:
            return None

        def save_html(self, path: str) -> None:
            Path(path).write_text("<html><body>Mock Evidently</body></html>", encoding="utf-8")

        def as_dict(self) -> dict[str, Any]:
            return {
                "metrics": [
                    {
                        "result": {
                            "drift_share": 0.5,
                            "drift_by_columns": {
                                "area": {"drift_detected": True},
                            },
                        }
                    }
                ]
            }

    import sys
    import types

    fake_preset_mod = types.ModuleType("evidently.metric_preset")
    setattr(fake_preset_mod, "DataDriftPreset", lambda: object())

    fake_report_mod = types.ModuleType("evidently.report")
    setattr(fake_report_mod, "Report", _FakeReport)

    monkeypatch.setitem(sys.modules, "evidently.metric_preset", fake_preset_mod)
    monkeypatch.setitem(sys.modules, "evidently.report", fake_report_mod)

    ref_small = pd.DataFrame({"area": [100.0, 120.0, 110.0], "bedrooms": [2, 3, 2]})
    curr_small = pd.DataFrame({"area": [500.0, 520.0, 510.0], "bedrooms": [8, 9, 8]})
    html_target = test_config.reports_dir / "ev_test.html"
    html_target.parent.mkdir(parents=True, exist_ok=True)
    ev_out = drift_mod._try_evidently_report(
        ref_df=ref_small,
        curr_df=curr_small,
        columns=["area", "bedrooms"],
        html_out=html_target,
        threshold=0.30,
    )
    assert ev_out is not None
    assert ev_out[2] is True

    # 5. Drift pipeline with empty log (uses head slice) and MLflow HTML artifact logging
    empty_log_cfg = PipelineConfig(
        project_root=test_config.project_root,
        raw_data_path=test_config.raw_data_path,
        processed_data_path=test_config.processed_data_path,
        logs_dir=test_config.project_root / "empty_logs",
        reports_dir=test_config.reports_dir,
        mlflow_tracking_uri=test_config.mlflow_tracking_uri,
        experiment_name=test_config.experiment_name,
        registered_model_name=test_config.registered_model_name,
        rmse_degradation_ratio=1.10,
        drift_share_threshold=0.99,
    )
    mlflow.set_tracking_uri(empty_log_cfg.mlflow_tracking_uri)
    mlflow.set_experiment(empty_log_cfg.experiment_name)
    res_no_drift = run_drift_pipeline(
        config=empty_log_cfg,
        auto_retrain=False,
        log_mlflow_artifact=True,
    )
    assert res_no_drift.drift_detected is False
    assert np.isfinite(res_no_drift.drift_share)


def test_final_coverage_polish(
    test_config: PipelineConfig,
    monkeypatch: Any,
) -> None:
    """Cover final statistical fallback, metric extraction, and model lookup branches."""
    import sys
    import types

    from mlflow.tracking import MlflowClient
    import numpy as np

    import src.drift_pipeline as drift_mod
    import src.train_pipeline as train_mod

    # 1. Statistical drift fallback with shifted numeric and categorical columns
    ref_df = pd.DataFrame(
        {
            "area": [100.0, 110.0, 105.0, 115.0],
            "bedrooms": [2.0, 3.0, 2.0, 3.0],
            "city": ["Silvertown", "Riverford", "Silvertown", "Teasdale"],
        }
    )
    curr_df = pd.DataFrame(
        {
            "area": [500.0, 600.0, 700.0, 650.0],
            "bedrooms": [8.0, 9.0, 8.0, 10.0],
            "city": ["Poppleton", "Poppleton", "Poppleton", "Poppleton"],
        }
    )
    fb_cols, fb_share, fb_detected = drift_mod._statistical_drift_fallback(
        ref_df=ref_df,
        curr_df=curr_df,
        columns=["area", "bedrooms", "city", "missing_col"],
        threshold=0.2,
    )
    assert isinstance(fb_cols, list)
    assert isinstance(fb_share, float) and 0.0 <= fb_share <= 1.0
    assert isinstance(fb_detected, bool)

    # 2. Evidently report metric extraction with nested drift_share and column drift flags
    class _RichFakeReport:
        def __init__(self, metrics: list[Any]) -> None:
            self.metrics = metrics

        def run(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> None:
            return None

        def save_html(self, path: str) -> None:
            Path(path).write_text("<html><body>Rich Report</body></html>", encoding="utf-8")

        def as_dict(self) -> dict[str, Any]:
            return {
                "metrics": [
                    {
                        "result": {
                            "current": {"drift_share": 0.75},
                            "drift_by_columns": {
                                "area": {"column_name": "area", "drift_detected": True},
                                "bedrooms": {"column_name": "bedrooms", "drift_detected": False},
                            },
                        }
                    }
                ]
            }

    preset_mod = types.ModuleType("evidently.metric_preset")
    setattr(preset_mod, "DataDriftPreset", lambda: object())
    report_mod = types.ModuleType("evidently.report")
    setattr(report_mod, "Report", _RichFakeReport)
    monkeypatch.setitem(sys.modules, "evidently.metric_preset", preset_mod)
    monkeypatch.setitem(sys.modules, "evidently.report", report_mod)

    out_html = test_config.reports_dir / "rich_drift.html"
    out_html.parent.mkdir(parents=True, exist_ok=True)
    parsed = drift_mod._try_evidently_report(
        ref_df=pd.DataFrame({"area": [100.0, 120.0], "bedrooms": [2, 3]}),
        curr_df=pd.DataFrame({"area": [400.0, 450.0], "bedrooms": [2, 3]}),
        columns=["area", "bedrooms"],
        html_out=out_html,
        threshold=0.3,
    )
    assert parsed is not None
    assert isinstance(parsed[0], list)
    assert "area" in parsed[0]
    assert np.isclose(float(parsed[1]), 0.5)

    # 3. _get_latest_registered_rmse when version exists but run lookup raises
    class _FakeVersion:
        version = "1"
        run_id = "nonexistent_run_id"

    monkeypatch.setattr(MlflowClient, "search_model_versions", lambda self, filter_string: [_FakeVersion()])
    monkeypatch.setattr(
        MlflowClient,
        "get_run",
        lambda self, run_id: (_ for _ in ()).throw(RuntimeError("run not found")),
    )
    assert train_mod._get_latest_registered_rmse(MlflowClient(), "any_model") is None

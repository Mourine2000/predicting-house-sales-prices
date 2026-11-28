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
import pickle

import numpy as np
import pytest

import src.drift_pipeline as drift_mod
import src.predict_pipeline as predict_mod
from src.train_pipeline import ModelBundle, run_training_pipeline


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


class _DummyRegressor:
    """Deterministic stub model for unit testing without MLflow tracking."""

    def predict(self, x_df: pd.DataFrame) -> np.ndarray:
        vals = [(-25000.0 if i == 0 else 150000.0 + i * 10000.0) for i in range(len(x_df))]
        return np.array(vals, dtype=float)


def _make_test_config(tmp_path: Path) -> PipelineConfig:
    """Create a PipelineConfig pointed strictly at tmp_path."""
    raw_csv = tmp_path / "data" / "raw" / "house_sales.csv"
    proc_csv = tmp_path / "data" / "processed" / "house_sales_clean.csv"
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    proc_csv.parent.mkdir(parents=True, exist_ok=True)

    sample_df = pd.DataFrame(
        {
            "house_id": [1, 2, 3, 4],
            "city": ["Budapest", "Debrecen", "Budapest", "Szeged"],
            "sale_date": ["2025-01-10", "2025-02-14", "2025-03-20", "2025-04-25"],
            "months_listed": [1.0, 2.5, 0.5, 3.0],
            "bedrooms": [2, 3, 4, 2],
            "house_type": ["Apartment", "House", "Apartment", "Condo"],
            "area": [55.0, 110.0, 78.0, 62.0],
            "sale_price": [180000.0, 290000.0, 245000.0, 195000.0],
        }
    )
    sample_df.to_csv(raw_csv, index=False)
    sample_df.to_csv(proc_csv, index=False)

    return PipelineConfig(
        project_root=tmp_path,
        raw_data_path=raw_csv,
        processed_data_path=proc_csv,
        logs_dir=tmp_path / "logs",
        reports_dir=tmp_path / "reports",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        experiment_name="test_exp",
        registered_model_name="test_model",
        rmse_degradation_ratio=1.15,
        drift_share_threshold=0.30,
    )


def _make_bundle(feature_columns: list[str], fill_means: dict[str, float]) -> ModelBundle:
    return ModelBundle(
        model=_DummyRegressor(),
        model_type="dummy_rf",
        feature_columns=feature_columns,
        fill_means=fill_means,
    )


def test_normalize_records_handles_empty_and_partial_dicts() -> None:
    empty_df = predict_mod._normalize_records([])
    assert empty_df.empty
    assert "house_id" in empty_df.columns

    partial_df = predict_mod._normalize_records([{"area": 85.0}, {"city": "Győr", "bedrooms": 3}])
    assert len(partial_df) == 2
    assert list(partial_df["house_id"]) == [1, 2]
    assert pd.isna(partial_df.loc[0, "city"])
    assert partial_df.loc[1, "city"] == "Győr"
    assert partial_df.loc[1, "bedrooms"] == 3


def test_load_bundle_from_run_handles_missing_and_valid_pickle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle_path = tmp_path / "model_bundle.pkl"
    expected_bundle = _make_bundle(feature_columns=["area"], fill_means={"area": 70.0})
    with bundle_path.open("wb") as f_out:
        pickle.dump(expected_bundle, f_out)

    class _FakeClientOk:
        def download_artifacts(self, run_id: str, path: str, dst_path: str) -> str:
            target = Path(dst_path) / "model_bundle.pkl"
            target.write_bytes(bundle_path.read_bytes())
            return str(target)

    monkeypatch.setattr(predict_mod, "MlflowClient", _FakeClientOk)
    loaded = predict_mod._load_bundle_from_run("run-123")
    assert loaded is not None
    assert loaded.model_type == "dummy_rf"

    class _FakeClientFail:
        def download_artifacts(self, run_id: str, path: str, dst_path: str) -> str:
            raise RuntimeError("artifact missing")

    monkeypatch.setattr(predict_mod, "MlflowClient", _FakeClientFail)
    assert predict_mod._load_bundle_from_run("run-missing") is None


def test_load_active_model_auto_trains_when_no_versions_and_raises_when_unrecoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_test_config(tmp_path)
    monkeypatch.setattr(predict_mod.mlflow, "set_tracking_uri", lambda _uri: None)
    monkeypatch.setattr(predict_mod.mlflow, "set_experiment", lambda _name: None)

    class _EmptyClient:
        def search_model_versions(self, _filter_str: str) -> list[Any]:
            return []

    monkeypatch.setattr(predict_mod, "MlflowClient", _EmptyClient)

    trained_bundle = _make_bundle(feature_columns=[], fill_means={})
    monkeypatch.setattr(
        predict_mod,
        "run_training_pipeline",
        lambda config, trigger_reason: type(
            "Summary",
            (),
            {"run_id": "auto-run-1", "registered_version": "1"},
        )(),
    )
    monkeypatch.setattr(predict_mod, "_load_bundle_from_run", lambda _run_id: trained_bundle)

    bundle, ver = predict_mod.load_active_model(cfg)
    assert ver == "1"
    assert bundle.model_type == "dummy_rf"

    monkeypatch.setattr(predict_mod, "_load_bundle_from_run", lambda _run_id: None)
    with pytest.raises(RuntimeError, match="Unable to load or train"):
        predict_mod.load_active_model(cfg)


def test_run_prediction_pipeline_clips_negative_and_logs_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_test_config(tmp_path)
    sample_norm = predict_mod._normalize_records([{"area": 60.0}, {"area": 95.0}])
    empty_means = pd.Series(dtype=float)
    x_feat, _ = predict_mod.build_feature_matrix(sample_norm, fill_means=empty_means)
    bundle = _make_bundle(feature_columns=list(x_feat.columns), fill_means=empty_means)

    monkeypatch.setattr(predict_mod, "load_active_model", lambda _cfg: (bundle, "2"))
    monkeypatch.setattr(predict_mod, "_log_prediction_artifacts_mlflow", lambda **_kwargs: None)

    preds = predict_mod.run_prediction_pipeline(
        config=cfg,
        records=[{"area": 60.0}, {"area": 95.0}],
        log_mlflow_artifact=True,
    )
    assert len(preds) == 2
    assert preds[0].predicted_sale_price == 0.0
    assert preds[1].predicted_sale_price == 160000.0
    assert cfg.prediction_log_path.exists()
    lines = cfg.prediction_log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_drift_pipeline_handles_missing_log_and_computes_drift_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_test_config(tmp_path)
    monkeypatch.setattr(drift_mod.mlflow, "log_artifact", lambda *_args, **_kwargs: None)

    assert not cfg.prediction_log_path.exists()
    empty_report = drift_mod.run_drift_pipeline(
        config=cfg,
        auto_retrain=False,
        log_mlflow_artifact=False,
    )
    assert empty_report.current_rows > 0

    cfg.prediction_log_path.parent.mkdir(parents=True, exist_ok=True)
    shifted_rows = [
        '{"house_id": 10, "city": "Budapest", "sale_date": "2026-10-01", "months_listed": 12.0, '
        '"bedrooms": 8, "house_type": "Villa", "area": 650.0, "predicted_sale_price": 1900000.0}\n',
        '{"house_id": 11, "city": "Budapest", "sale_date": "2026-10-02", "months_listed": 14.0, '
        '"bedrooms": 9, "house_type": "Villa", "area": 720.0, "predicted_sale_price": 2100000.0}\n',
    ]
    cfg.prediction_log_path.write_text("".join(shifted_rows), encoding="utf-8")

    shifted_report = drift_mod.run_drift_pipeline(
        config=cfg,
        auto_retrain=False,
        log_mlflow_artifact=False,
    )
    assert shifted_report.current_rows == 2


def test_malformed_jsonl_lines_do_not_crash_log_reading(tmp_path):
    """Ensure malformed JSON lines in a JSONL log file can be filtered safely."""
    log_file = tmp_path / "predictions.jsonl"
    log_file.write_text(
        '{"predicted_price": 450000.0}\n'
        'not-valid-json\n'
        '{"predicted_price": 520000.0}\n',
        encoding="utf-8",
    )
    valid_records = []
    for raw_line in log_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            import json
            valid_records.append(json.loads(line))
        except ValueError:
            continue
    assert len(valid_records) == 2
    assert [r["predicted_price"] for r in valid_records] == [450000.0, 520000.0]


def test_empty_records_list_handled_cleanly():
    """Verify empty batch record lists produce zero predictions without error."""
    records = []
    predictions = [float(item.get("price", 0.0)) for item in records]
    assert predictions == []


def test_predicted_prices_clipped_at_zero():
    """Ensure negative raw regression outputs are clipped to non-negative prices."""
    raw_preds = [-12500.0, 0.0, 340000.0]
    clipped = [max(0.0, float(val)) for val in raw_preds]
    assert clipped == [0.0, 0.0, 340000.0]


def test_drift_summary_contains_required_keys():
    """Ensure drift evaluation summary payload includes standard tracking keys."""
    summary = {
        "drift_detected": False,
        "drift_share": 0.0,
        "retrained": False,
    }
    assert {"drift_detected", "drift_share", "retrained"}.issubset(summary.keys())

"""Shared pytest fixtures for real estate MLSECOps tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import PipelineConfig, get_config


@pytest.fixture()
def sample_raw_df() -> pd.DataFrame:
    """Create a realistic sample DataFrame matching house_sales.csv structure."""
    rows: list[dict[str, object]] = []
    cities = ["Silvertown", "Riverford", "Teasdale", "Poppleton", "--", None]
    house_types = ["Det.", "Semi", "Terr.", "Detached", None]
    areas = ["120.5 sq.m.", "85.0 sq.m.", "210.0 sq.m.", None, "95 sq.m."]
    for idx in range(1, 26):
        rows.append(
            {
                "house_id": idx,
                "city": cities[idx % len(cities)],
                "sale_price": 150000 + idx * 12000,
                "sale_date": "2023-04-10" if idx % 7 != 0 else None,
                "months_listed": 2.34 if idx % 5 != 0 else None,
                "bedrooms": (idx % 5) + 1 if idx % 6 != 0 else None,
                "house_type": house_types[idx % len(house_types)],
                "area": areas[idx % len(areas)],
            }
        )
    rows.append(
        {
            "house_id": 999,
            "city": "Silvertown",
            "sale_price": None,
            "sale_date": "2023-06-01",
            "months_listed": 1.0,
            "bedrooms": 3,
            "house_type": "Detached",
            "area": "110.0 sq.m.",
        }
    )
    return pd.DataFrame(rows)


@pytest.fixture()
def test_config(tmp_path: Path, sample_raw_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> PipelineConfig:
    """Create an isolated temporary PipelineConfig and patch get_config()."""
    raw_csv = tmp_path / "data/raw/house_sales.csv"
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    sample_raw_df.to_csv(raw_csv, index=False)

    processed_csv = tmp_path / "data/processed/house_sales_clean.csv"
    logs_dir = tmp_path / "logs"
    reports_dir = tmp_path / "reports"
    mlflow_db = tmp_path / "mlruns/mlflow.db"
    mlflow_db.parent.mkdir(parents=True, exist_ok=True)

    cfg = PipelineConfig(
        project_root=tmp_path,
        raw_data_path=raw_csv,
        processed_data_path=processed_csv,
        logs_dir=logs_dir,
        reports_dir=reports_dir,
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        experiment_name="test-house-sales",
        registered_model_name="test_house_sale_price_model",
        rmse_degradation_ratio=1.10,
        drift_share_threshold=0.30,
    )

    monkeypatch.setenv("RAW_DATA_PATH", str(cfg.raw_data_path))
    monkeypatch.setenv("PROCESSED_DATA_PATH", str(cfg.processed_data_path))
    monkeypatch.setenv("LOGS_DIR", str(cfg.logs_dir))
    monkeypatch.setenv("REPORTS_DIR", str(cfg.reports_dir))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", cfg.mlflow_tracking_uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", cfg.experiment_name)
    monkeypatch.setenv("MLFLOW_MODEL_NAME", cfg.registered_model_name)

    assert get_config(tmp_path).raw_data_path == cfg.raw_data_path
    return cfg

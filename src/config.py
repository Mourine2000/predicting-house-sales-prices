"""Configuration settings for the real estate MLSECOps pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration paths and thresholds."""

    project_root: Path
    raw_data_path: Path
    processed_data_path: Path
    logs_dir: Path
    reports_dir: Path
    mlflow_tracking_uri: str
    experiment_name: str
    registered_model_name: str
    rmse_degradation_ratio: float
    drift_share_threshold: float

    @property
    def prediction_log_path(self) -> Path:
        """Path to JSONL prediction and request log file."""
        return self.logs_dir / "predictions.jsonl"

    @property
    def drift_report_html_path(self) -> Path:
        """Path to generated EvidentlyAI HTML drift report."""
        return self.reports_dir / "drift_report.html"

    @property
    def drift_summary_json_path(self) -> Path:
        """Path to JSON drift metrics summary."""
        return self.reports_dir / "drift_summary.json"


def get_config(base_dir: Path | None = None) -> PipelineConfig:
    """Build PipelineConfig from environment variables and project paths."""
    root = base_dir if base_dir is not None else Path(__file__).resolve().parent.parent
    raw_path = Path(os.getenv("RAW_DATA_PATH", str(root / "data/raw/house_sales.csv")))
    processed_path = Path(
        os.getenv("PROCESSED_DATA_PATH", str(root / "data/processed/house_sales_clean.csv"))
    )
    logs_dir = Path(os.getenv("LOGS_DIR", str(root / "logs")))
    reports_dir = Path(os.getenv("REPORTS_DIR", str(root / "reports")))
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{root / 'mlflow.db'}")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "house-sales-price-prediction")
    model_name = os.getenv("MLFLOW_MODEL_NAME", "house_sale_price_regressor")

    rmse_ratio = float(os.getenv("RMSE_DEGRADATION_RATIO", "1.10"))
    drift_threshold = float(os.getenv("DRIFT_SHARE_THRESHOLD", "0.30"))

    return PipelineConfig(
        project_root=root,
        raw_data_path=raw_path,
        processed_data_path=processed_path,
        logs_dir=logs_dir,
        reports_dir=reports_dir,
        mlflow_tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        registered_model_name=model_name,
        rmse_degradation_ratio=rmse_ratio,
        drift_share_threshold=drift_threshold,
    )

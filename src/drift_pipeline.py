"""Data and prediction drift detection using EvidentlyAI and auto-retrain triggers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.data_pipeline import FEATURE_COLUMNS, add_features, clean_house_sales, load_raw_data
from src.train_pipeline import TrainingSummary, run_training_pipeline


@dataclass(frozen=True)
class DriftReportResult:
    """Summary of drift evaluation and optional retraining action."""

    generated_at: str
    reference_rows: int
    current_rows: int
    drifted_columns: list[str]
    drift_share: float
    drift_detected: bool
    retrained: bool
    report_html_path: str
    summary_json_path: str
    retrain_summary: TrainingSummary | None


def load_logged_predictions(log_path: Path) -> pd.DataFrame:
    """Load logged prediction JSONL records into a DataFrame."""
    if not log_path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as f_in:
        for line in f_in:
            stripped = line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                rows.append(parsed)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _statistical_drift_fallback(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    columns: list[str],
    threshold: float,
) -> tuple[list[str], float, bool]:
    """Compute column shift ratio via normalized mean shift as fallback."""
    drifted: list[str] = []
    checked = 0
    for col in columns:
        if col not in ref_df.columns or col not in curr_df.columns:
            continue
        ref_num = pd.to_numeric(ref_df[col], errors="coerce")
        curr_num = pd.to_numeric(curr_df[col], errors="coerce")
        if not isinstance(ref_num, pd.Series) or not isinstance(curr_num, pd.Series):
            continue
        ref_vals = ref_num.dropna().to_numpy(dtype=float)
        curr_vals = curr_num.dropna().to_numpy(dtype=float)
        if len(ref_vals) == 0 or len(curr_vals) == 0:
            continue
        checked += 1
        ref_std = float(np.std(ref_vals))
        scale = ref_std if ref_std > 1e-6 else max(abs(float(np.mean(ref_vals))), 1.0)
        mean_diff = abs(float(np.mean(curr_vals)) - float(np.mean(ref_vals))) / scale
        if mean_diff > 0.5:
            drifted.append(col)

    share = round(len(drifted) / checked, 4) if checked > 0 else 0.0
    return drifted, share, share >= threshold


def _try_evidently_report(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    columns: list[str],
    html_out: Path,
    threshold: float,
) -> tuple[list[str], float, bool] | None:
    """Attempt generating an EvidentlyAI report and extracting drift share."""
    try:
        from evidently.metric_preset import DataDriftPreset  # type: ignore[import-not-found]
        from evidently.report import Report  # type: ignore[import-not-found]
    except Exception:
        return None

    eval_cols = [c for c in columns if c in ref_df.columns and c in curr_df.columns]
    if not eval_cols:
        return None

    try:
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df[eval_cols], current_data=curr_df[eval_cols])
        report.save_html(str(html_out))
        raw_dict = report.as_dict()
    except Exception:
        return None

    drifted_cols: list[str] = []
    drift_share: float | None = None

    metrics_list = raw_dict.get("metrics", [])
    if isinstance(metrics_list, list):
        for item in metrics_list:
            if not isinstance(item, dict):
                continue
            result_obj = item.get("result", {})
            if not isinstance(result_obj, dict):
                continue
            if "drift_share" in result_obj and result_obj["drift_share"] is not None:
                drift_share = float(result_obj["drift_share"])
            drift_by_cols = result_obj.get("drift_by_columns", {})
            if isinstance(drift_by_cols, dict):
                for col_name, col_info in drift_by_cols.items():
                    if isinstance(col_info, dict) and col_info.get("drift_detected") is True:
                        drifted_cols.append(str(col_name))

    if drift_share is None:
        checked = len(eval_cols)
        drift_share = round(len(drifted_cols) / checked, 4) if checked > 0 else 0.0
    else:
        drift_share = round(float(drift_share), 4)

    return drifted_cols, drift_share, drift_share >= threshold


def _write_fallback_html(
    html_out: Path,
    ref_rows: int,
    curr_rows: int,
    drifted_cols: list[str],
    drift_share: float,
    drift_detected: bool,
) -> None:
    """Write a clean HTML summary report when Evidently HTML export is unavailable."""
    cols_text = ", ".join(drifted_cols) if drifted_cols else "None"
    status_text = "DRIFT DETECTED" if drift_detected else "NO SIGNIFICANT DRIFT"
    html_content = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>EvidentlyAI Drift Report</title></head><body>"
        "<h1>Real Estate Model Drift Report</h1>"
        f"<p><strong>Status:</strong> {status_text}</p>"
        f"<p><strong>Reference Rows:</strong> {ref_rows} | "
        f"<strong>Current Rows:</strong> {curr_rows}</p>"
        f"<p><strong>Drift Share:</strong> {drift_share:.2%}</p>"
        f"<p><strong>Drifted Columns:</strong> {cols_text}</p>"
        "</body></html>"
    )
    html_out.write_text(html_content, encoding="utf-8")


def run_drift_pipeline(
    config: PipelineConfig,
    auto_retrain: bool = True,
    log_mlflow_artifact: bool = True,
) -> DriftReportResult:
    """Evaluate drift between reference data and logged requests/predictions."""
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    if config.processed_data_path.exists():
        ref_clean = pd.read_csv(config.processed_data_path)
    else:
        ref_clean = clean_house_sales(load_raw_data(config.raw_data_path))

    ref_featured = add_features(ref_clean)
    logged_df = load_logged_predictions(config.prediction_log_path)

    if logged_df.empty:
        curr_featured = ref_featured.head(min(10, len(ref_featured))).copy()
    else:
        curr_featured = add_features(logged_df)
        if "predicted_sale_price" in logged_df.columns:
            curr_featured["predicted_sale_price"] = pd.to_numeric(
                logged_df["predicted_sale_price"], errors="coerce"
            )

    eval_cols = list(FEATURE_COLUMNS)
    if "predicted_sale_price" in curr_featured.columns:
        if "sale_price" in ref_featured.columns:
            ref_featured["predicted_sale_price"] = pd.to_numeric(
                ref_featured["sale_price"], errors="coerce"
            )
            eval_cols.append("predicted_sale_price")

    evidently_out = _try_evidently_report(
        ref_df=ref_featured,
        curr_df=curr_featured,
        columns=eval_cols,
        html_out=config.drift_report_html_path,
        threshold=config.drift_share_threshold,
    )

    if evidently_out is not None:
        drifted_cols, drift_share, drift_detected = evidently_out
    else:
        drifted_cols, drift_share, drift_detected = _statistical_drift_fallback(
            ref_df=ref_featured,
            curr_df=curr_featured,
            columns=eval_cols,
            threshold=config.drift_share_threshold,
        )
        _write_fallback_html(
            html_out=config.drift_report_html_path,
            ref_rows=int(len(ref_featured)),
            curr_rows=int(len(curr_featured)),
            drifted_cols=drifted_cols,
            drift_share=drift_share,
            drift_detected=drift_detected,
        )

    retrain_summary: TrainingSummary | None = None
    retrained = False
    if drift_detected and auto_retrain:
        retrain_summary = run_training_pipeline(
            config=config,
            trigger_reason=f"auto_retrain_drift_share_{drift_share:.4f}",
        )
        retrained = True

    summary_payload: dict[str, Any] = {
        "generated_at": generated_at,
        "reference_rows": int(len(ref_featured)),
        "current_rows": int(len(curr_featured)),
        "drifted_columns": drifted_cols,
        "drift_share": drift_share,
        "drift_detected": drift_detected,
        "retrained": retrained,
    }
    config.drift_summary_json_path.write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )

    if log_mlflow_artifact:
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow.set_experiment(config.experiment_name)
        with mlflow.start_run(run_name="drift_check"):
            mlflow.log_metric("drift_share", float(drift_share))
            mlflow.log_metric("drift_detected_flag", 1.0 if drift_detected else 0.0)
            mlflow.log_metric("retrained_flag", 1.0 if retrained else 0.0)
            with tempfile.TemporaryDirectory() as tmp_dir:
                summary_tmp = Path(tmp_dir) / "drift_summary.json"
                summary_tmp.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(summary_tmp), artifact_path="drift_artifacts")
                if config.drift_report_html_path.exists():
                    mlflow.log_artifact(
                        str(config.drift_report_html_path),
                        artifact_path="drift_artifacts",
                    )

    return DriftReportResult(
        generated_at=generated_at,
        reference_rows=int(len(ref_featured)),
        current_rows=int(len(curr_featured)),
        drifted_columns=drifted_cols,
        drift_share=drift_share,
        drift_detected=drift_detected,
        retrained=retrained,
        report_html_path=str(config.drift_report_html_path),
        summary_json_path=str(config.drift_summary_json_path),
        retrain_summary=retrain_summary,
    )

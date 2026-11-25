"""Thin Streamlit dashboard displaying EvidentlyAI drift reports and predictions."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.config import get_config
from src.drift_pipeline import load_logged_predictions, run_drift_pipeline

st.set_page_config(page_title="Real Estate MLSECOps Monitor", layout="wide")
st.title("Real Estate House Sales — MLSECOps & EvidentlyAI Drift Monitor")

cfg = get_config()

if st.button("Run Drift Check Now"):
    run_drift_pipeline(config=cfg, auto_retrain=False, log_mlflow_artifact=False)

summary_path = cfg.drift_summary_json_path
if summary_path.exists():
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    col1, col2, col3 = st.columns(3)
    col1.metric("Drift Share", f"{float(summary_data.get('drift_share', 0.0)):.2%}")
    col2.metric("Drift Detected", str(summary_data.get("drift_detected", False)))
    col3.metric("Logged Predictions", str(summary_data.get("current_rows", 0)))
    st.json(summary_data)
else:
    st.info("No drift summary generated yet. Click 'Run Drift Check Now' or call /drift.")

report_html_path = cfg.drift_report_html_path
if report_html_path.exists():
    st.subheader("EvidentlyAI Drift Report")
    html_text = report_html_path.read_text(encoding="utf-8")
    st.components.v1.html(html_text, height=700, scrolling=True)

logged_df = load_logged_predictions(cfg.prediction_log_path)
st.subheader("Recent Logged Predictions")
if not logged_df.empty:
    st.dataframe(logged_df.tail(25), use_container_width=True)
else:
    st.caption("No prediction logs recorded yet.")

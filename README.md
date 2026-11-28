# Real Estate House Sales MLSECOps Pipeline

End-to-end containerized MLSECOps pipeline for real estate house price prediction (`house_sales.csv`), model registry and experiment tracking, batch inference logging, data/prediction drift detection, and automated retraining.

## Architecture & Services

All services run on `python:3.12-slim` containers orchestrated via `docker-compose.yml` with shared bind mounts (`./data`, `./logs`, `./reports`, `./mlruns`, `./airflow/dags`):

| Service | Container Name | Host Port | Purpose |
| :--- | :--- | :--- | :--- |
| **MLflow** | `mlsecops-mlflow` | `http://localhost:5000` | Experiment tracking, run metrics/artifacts, and registered model versions (`sqlite:///app/mlruns/mlflow.db`). |
| **FastAPI** | `mlsecops-api` | `http://localhost:8001` | REST inference and pipeline triggers (`/train`, `/predict`, `/drift`, OpenAPI docs at `/docs`). |
| **Streamlit** | `mlsecops-streamlit` | `http://localhost:8501` | Interactive UI for house price predictions, training/drift triggers, and report viewing. |
| **Airflow** | `mlsecops-airflow` | `http://localhost:8081` | Orchestrates scheduled/manual pipeline runs via `house_sales_mlsecops_pipeline` DAG. |

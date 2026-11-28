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

## Setup & Verification

Start the full stack from the project root without relying on host virtual environments:

~~~bash
docker compose up -d --build
docker compose ps
~~~

Check HTTP reachability across all four services:

~~~bash
curl -s -o /dev/null -w "MLflow (5000):    HTTP %{http_code}\n" -L [http://127.0.0.1:5000/](http://127.0.0.1:5000/)
curl -s -o /dev/null -w "FastAPI (8001):   HTTP %{http_code}\n" -L [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)
curl -s -o /dev/null -w "Streamlit (8501): HTTP %{http_code}\n" -L [http://127.0.0.1:8501/](http://127.0.0.1:8501/)
curl -s -o /dev/null -w "Airflow (8081):   HTTP %{http_code}\n" -L [http://127.0.0.1:8081/](http://127.0.0.1:8081/)
~~~

Run static type checking, linting, and unit tests inside `mlsecops-api`:

~~~bash
docker exec mlsecops-api pyright /app/src
docker exec mlsecops-api flake8 /app/src /app/tests /app/streamlit_app
docker exec mlsecops-api pytest /app/tests
~~~

## Verification Screenshots

Live screenshots captured from the running stack are stored in `docs/screenshots/`:

- `docs/screenshots/MLFlow_logs.png` — MLflow tracking server and run logs
- `docs/screenshots/FASTAPI_predict.png`, `FASTAPI_drift.png`, `FASTAPI_drift2.png` — FastAPI Swagger UI and endpoint responses
- `docs/screenshots/streamlit_drift_report.png`, `streamlit_drift_report2.png` — Streamlit UI predictions and drift reports
- `docs/screenshots/airflow_successful_dag.png` — Airflow `house_sales_mlsecops_pipeline` successful DAG run

## AI Usage Note

AI assistance was used during development to help structure unit tests, debug Docker Compose startup/port bindings and host header settings, and draft documentation. All generated code, configuration changes, tests, and container behaviors were reviewed, executed, and verified locally before committing.

## Technical Debt & Known Limitations

- **SQLite backends for MLflow and Airflow:** Local SQLite tracking/metadata stores suit single-node development and grading runs, but production deployments should move to PostgreSQL with dedicated concurrency and artifact storage controls.
- **Container startup supervision:** `mlsecops-airflow` manages background scheduler/triggerer processes alongside a single-worker webserver in the container command; a dedicated multi-service process manager or separate containers per component would improve fault isolation.
- **Host file ownership on bind mounts:** Files created inside containers on bind-mounted paths (`./logs`, `./reports`, `./mlruns`) can be owned by `root` on the host unless user/group mapping or post-run permission cleanup is applied.
- **Test runner environment:** `pytest` runs inside `mlsecops-api` via mounted `/app/tests`; adding `pytest-cov` directly to the API image or a dedicated CI runner would allow automated coverage enforcement in a single command.

## Repository Structure

~~~text
mlsecops-realestate/
├── airflow/dags/          # Airflow DAG (house_sales_mlsecops_pipeline)
├── data/raw/              # Source house_sales.csv dataset
├── docker/                # Container Dockerfiles (python:3.12-slim)
├── docs/screenshots/      # Live screenshots of MLflow, FastAPI, Streamlit, and Airflow
├── src/                   # Data, training, prediction, drift pipelines, and FastAPI app
├── streamlit_app/         # Streamlit interactive dashboard
├── tests/                 # Pytest unit test suite
└── docker-compose.yml     # Multi-service container orchestration
~~~

## End-to-End Smoke-Test Workflow

1. **Train & Register Model:** `POST http://127.0.0.1:8001/train` logs metrics (`rmse`, `mae`, `r2`) and registers `house_sale_price_regressor` in MLflow (`http://127.0.0.1:5000`).
2. **Batch Prediction & Logging:** `POST http://127.0.0.1:8001/predict` returns house price estimates and appends structured entries to `./logs`.
3. **Drift Detection:** `POST http://127.0.0.1:8001/drift` evaluates feature/target drift and writes HTML/JSON reports to `./reports`.
4. **Orchestration & UI:** Unpause and trigger `house_sales_mlsecops_pipeline` in Airflow (`http://127.0.0.1:8081`) and inspect predictions and drift reports in Streamlit (`http://127.0.0.1:8501`).

## Submission Packaging

Create a clean `<NEPTUN>.zip` archive from the repository root excluding Git metadata, virtual environments, and Python/test caches:

~~~bash
zip -r <NEPTUN>.zip . -x ".git/*" ".venv/*" "venv/*" "__pycache__/*" "*/__pycache__/*" ".pytest_cache/*" "*/.pytest_cache/*" ".mypy_cache/*" "*/.mypy_cache/*" "*.pyc" "*.pyo" "*.DS_Store"
~~~

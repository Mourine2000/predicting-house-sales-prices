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

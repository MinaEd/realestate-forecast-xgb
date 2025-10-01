#!/usr/bin/env bash
# dev helper: start mlflow tracking server locally (sqlite backend + local artifacts)
mkdir -p mlruns
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns \
  --host 0.0.0.0 --port 5000
# ---- Base Image ----
FROM python:3.12-slim

# ---- Install system dependencies (needed for shap, xgboost, etc.) ----
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# ---- Set Workdir ----
WORKDIR /app

# ---- Install Python dependencies ----
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Copy source code ----
COPY src ./src
COPY data ./data
COPY run_mlflow.sh ./run_mlflow.sh
# COPY notebooks ./notebooks

# ---- Expose FastAPI Port ----
EXPOSE 8000

# ---- Start FastAPI ----
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

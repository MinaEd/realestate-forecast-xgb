# 🏠 Real Estate Forecasting

**Trend Analysis and Housing Price Prediction for US States**  
A **production-grade machine learning project** that leverages **XGBoost, FastAPI, Docker, and MLflow** to forecast US housing trends at the state level.

---

## 🚀 Overview
This project predicts **Zillow Home Value Index (ZHVI)** trends across all US states.  
It integrates **MLOps best practices** with:

- 📊 **Exploratory Data Analysis (EDA)** for understanding housing trends.  
- 🤖 **XGBoost models** with multiple trials tracked in **MLflow**.  
- 📈 **Feature importance and explainability** using **SHAP**.  
- 🖥️ **FastAPI** for serving predictions as a REST API.  
- 🐳 **Dockerized deployment** for portability and production readiness.  

---

## ✨ Features
- ✅ Predict housing prices for a given year, month, and state.  
- ✅ Visualize **SHAP feature importances** and **residual plots**.  
- ✅ MLflow for experiment tracking & model registry.  
- ✅ FastAPI endpoint: `/predict` for real-time inference.  
- ✅ Dockerized container for deployment.  
- ✅ End-to-end pipeline covering **data → features → models → API → deployment**.  

---

## 📊 Model Results

The best performing model was an **XGBoost Regressor** with the following configuration:

- **Max Depth**: 4  
- **Learning Rate (eta)**: 0.05  
- **Objective**: `reg:squarederror`  

### ✅ Performance Metrics
| Metric | Value |
|--------|---------------------|
| MAE    | 3283.56 |
| MAPE   | 0.638 |
| R²     | 0.998 |
| RMSE   | 7098.90 |

These results demonstrate strong predictive power and reliability for **Real Estate Forecasting** across US states.

---

### 🏆 Champion Model
- **Registered in MLflow**: `RealEstateXGB (v3)`
- **Source Code**: [`src/models/train.py`](src/models/train.py)

---

## 🛠️ Tech Stack

- **Languages**: Python 3.12  
- **Machine Learning**: XGBoost, Scikit-learn  
- **Experiment Tracking**: MLflow  
- **API**: FastAPI, Uvicorn  
- **Containerization**: Docker, Docker Compose  
- **CI/CD**: GitHub Actions  
- **Explainability**: SHAP  

---

## 📌 MLOps Principles Followed

- Reproducible experiments (**MLflow tracking**)  
- Containerized deployments (**Docker**)  
- Automated CI/CD (**GitHub Actions**)  
- Clear separation of **data, features, models, API**  

---

## 📂 Project Structure


```bash
realestate-forecast-xgb/
│
├── .github/workflows/ci.yml       # CI pipeline (GitHub Actions)
├── artifacts/                     # Exported plots, reports
├── data/                          
│   ├── raw/                       # Original datasets (ZHVI.csv, etc.)
│   └── processed/                 # Cleaned feature-ready datasets
├── mlruns/                        # MLflow experiment tracking
├── notebooks/                     # Jupyter notebooks (EDA, trials)
│   └── EDA.ipynb
├── src/                           
│   ├── api/                       # FastAPI app
│   │   ├── __init__.py
│   │   └── main.py                 # API entrypoint
│   ├── data/                       # Data loading utils
│   ├── features/                   # Feature engineering
│   ├── models/                     # Model training & prediction
│   │   ├── train.py
│   │   └── predict.py
│   └── utils/                      # Helper utils (MLflow, logging, etc.)
├── Dockerfile                      # Container definition
├── docker-compose.yml              # Compose for services
├── requirements.txt                # Python dependencies
├── run_mlflow.sh                   # Script to launch MLflow tracking server
└── README.md                       # Project documentation
```

---

## ⚙️ Installation

### 1️⃣ Clone the Repository
```bash
# Clone the repo
git clone https://github.com/MinaEd/realestate-forecast-xgb.git
cd realestate-forecast-xgb
```

### 2️⃣ Local Development (with venv)
```bash
python -m venv venv
source venv/bin/activate   # (Linux/Mac)
venv\Scripts\activate      # (Windows)

pip install -r requirements.txt
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

Example Request
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "year": 2025,
    "month": 10,
    "quarter": 4,
    "state_id": 5,
    "zhvi_lag_1": 500000,
    "zhvi_lag_3": 495000,
    "zhvi_lag_6": 480000,
    "zhvi_lag_12": 450000
}'
```

API will be available at:
👉 http://localhost:8000

### 3️⃣ Docker Deployment

```bash
Build and run container:

docker build -t minaed/realestate:latest .
docker run -d --name realestate-api -p 8000:8000 minaed/realestate:latest


Or pull from Docker Hub:

docker pull minaed/realestate:latest
docker run -d --name realestate-api -p 8000:8000 minaed/realestate:latest
```
📌 Access API at 👉 http://localhost:8000/docs

### 4️⃣ (Optional) Docker Compose
```bash
docker-compose up --build
```

---

## 👤 Author

Mina Edwar Dawood
AI Engineer | ML/DL Researcher | MLOps Enthusiast

---

## 🏆 Acknowledgements

- **Zillow dataset (ZHVI)** for housing market values  
- **Open-source libraries & ML community**  

---
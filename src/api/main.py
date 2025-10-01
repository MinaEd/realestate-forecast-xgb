from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# Import predict from models
from src.models.predict import predict

# ✅ FastAPI app
app = FastAPI(
    title="Real Estate Forecast API",
    description="Serve XGBoost model predictions for housing prices",
    version="1.0.0"
)

# ✅ Request schema
class PredictionRequest(BaseModel):
    year: int
    month: int
    quarter: int
    state_id: int
    zhvi_lag_1: float
    zhvi_lag_3: float
    zhvi_lag_6: float
    zhvi_lag_12: float

# ✅ Healthcheck
@app.get("/")
def read_root():
    return {"message": "Real Estate Forecast API is running"}

# ✅ Predict endpoint
@app.post("/predict")
def make_prediction(req: PredictionRequest):
    features = req.dict()
    result = predict(features)
    return {"prediction": float(result)}

# ✅ Run directly (for local dev)
if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)

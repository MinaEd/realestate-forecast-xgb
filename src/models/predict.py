import mlflow
import pandas as pd

def load_model(model_name="RealEstateXGB", version="3"):
    return mlflow.pyfunc.load_model(f"models:/{model_name}/{version}")

def predict(features: dict, model_name="RealEstateXGB", version="3"):
    model = load_model(model_name, version)
    df = pd.DataFrame([features])

    # 🔑 Enforce correct dtypes (match training)
    dtype_map = {
        "year": "int32",
        "month": "int32",
        "quarter": "int32",
        "state_id": "int32",
        "zhvi_lag_1": "float64",
        "zhvi_lag_3": "float64",
        "zhvi_lag_6": "float64",
        "zhvi_lag_12": "float64",
    }
    df = df.astype(dtype_map)

    preds = model.predict(df)
    return preds[0]

if __name__ == "__main__":
    sample = {
        ## Sample For State Id = 5!
        "year": 2025,
        "month": 10,
        "quarter": 4,
        "state_id": 5,
        "zhvi_lag_1": 500000.0,
        "zhvi_lag_3": 495000.0,
        "zhvi_lag_6": 480000.0,
        "zhvi_lag_12": 450000.0
    }
    print("Sample prediction:", predict(sample))

import mlflow
import mlflow.xgboost
import xgboost as xgb
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from src.features.make_features import make_features
from src.data.fetch_data import load_wide_state_zhvi
from mlflow.models.signature import infer_signature
import os


def safe_shap_explain(model, X_test, importance_df):
    """
    Try SHAP explainability. Fallback if TreeExplainer crashes.
    Returns list of generated artifact paths.
    """
    artifact_paths = []

    try:
        # Wrap booster into sklearn API for SHAP stability
        sk_model = XGBRegressor()
        sk_model._Booster = model

        explainer = shap.TreeExplainer(sk_model)
        shap_values = explainer.shap_values(X_test)

    except Exception as e:
        print(f"⚠️ SHAP TreeExplainer failed: {e}")
        print("➡️ Falling back to pred_contribs=True")
        shap_values = model.predict(xgb.DMatrix(X_test), pred_contribs=True)

        # Drop the last column (bias term) to fix shape mismatch
        shap_values = shap_values[:, :-1]

    # SHAP summary plot
    shap.summary_plot(shap_values, X_test, show=False)
    shap_summary_path = "shap_summary.png"
    plt.savefig(shap_summary_path, bbox_inches="tight")
    plt.close()
    artifact_paths.append(shap_summary_path)

    # Dependence plot for top feature
    if not importance_df.empty:
        top_feature = importance_df.iloc[0]["feature"]
        shap.dependence_plot(top_feature, shap_values, X_test, show=False)
        shap_dep_path = f"shap_dependence_{top_feature}.png"
        plt.savefig(shap_dep_path, bbox_inches="tight")
        plt.close()
        artifact_paths.append(shap_dep_path)

    return artifact_paths


def evaluate_and_log(model, X_train, X_test, y_test, params, run_name, register_model=True):
    """Train, evaluate, and log an XGBoost model with MLflow"""

    dtest = xgb.DMatrix(X_test, label=y_test)

    # Predictions
    preds = model.predict(dtest)

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

    # Log params & metrics
    mlflow.log_params(params)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)
    mlflow.log_metric("mape", mape)

    # Log model with schema
    signature = infer_signature(X_train, preds)
    input_example = X_train.iloc[:1]

    mlflow.xgboost.log_model(
        xgb_model=model,
        name="model",
        input_example=input_example,
        signature=signature,
        registered_model_name="RealEstateXGB" if register_model else None
    )

    # Description / tags
    mlflow.set_tag("mlflow.note.content",
        f"XGBoost model for Real Estate ZHVI forecasting.\n"
        f"Run: {run_name}\n"
        f"Features engineered with lags and rolling means."
    )

    # Residuals plot
    residuals = y_test - preds
    plt.figure(figsize=(8, 4))
    plt.hist(residuals, bins=30, alpha=0.7, color="red")
    plt.title("Residuals Distribution")
    plt.xlabel("Error")
    plt.ylabel("Frequency")
    residuals_path = "residuals.png"
    plt.savefig(residuals_path, bbox_inches="tight")
    plt.close()
    mlflow.log_artifact(residuals_path)

    # Feature importance plot
    importance = model.get_score(importance_type="weight")
    importance_df = pd.DataFrame(
        {"feature": list(importance.keys()), "importance": list(importance.values())}
    ).sort_values("importance", ascending=False)

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["feature"], importance_df["importance"])
    plt.title("Feature Importance")
    fi_path = "feature_importance.png"
    plt.savefig(fi_path, bbox_inches="tight")
    plt.close()
    mlflow.log_artifact(fi_path)

    # SHAP explainability (safe)
    shap_paths = safe_shap_explain(model, X_test, importance_df)
    for path in shap_paths:
        mlflow.log_artifact(path)

    print(f"✅ Run {run_name} done. RMSE={rmse:.2f}, MAE={mae:.2f}, R²={r2:.3f}, MAPE={mape:.2f}%")


def train(data_path):
    # Load and prepare data
    df_long = load_wide_state_zhvi(data_path)
    df_feat = make_features(df_long)

    # Train/test split (last 12 months as test)
    train_df = df_feat[df_feat['date'] < '2024-01-01']
    test_df = df_feat[df_feat['date'] >= '2024-01-01']

    X_train = train_df.drop(columns=['zhvi', 'date', 'state'])
    y_train = train_df['zhvi']
    X_test = test_df.drop(columns=['zhvi', 'date', 'state'])
    y_test = test_df['zhvi']

    dtrain = xgb.DMatrix(X_train, label=y_train)

    # Ensure experiment exists (rename if deleted before)
    try:
        mlflow.set_experiment("real-estate-forecast")
    except Exception:
        mlflow.set_experiment("real-estate-forecast-v2")

    # Try multiple parameter sets
    param_sets = [
        {"objective": "reg:squarederror", "max_depth": 4, "eta": 0.05},
        {"objective": "reg:squarederror", "max_depth": 6, "eta": 0.1},
        {"objective": "reg:squarederror", "max_depth": 8, "eta": 0.2}
    ]

    for i, params in enumerate(param_sets, start=1):
        run_name = f"xgb-depth{params['max_depth']}-eta{params['eta']}"
        with mlflow.start_run(run_name=run_name):
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=200,
                evals=[(xgb.DMatrix(X_test, label=y_test), "test")],
                early_stopping_rounds=20
            )

            evaluate_and_log(
                model, X_train, X_test, y_test, params,
                run_name,
                register_model=True if i == 1 else False
            )


if __name__ == "__main__":
    data_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "ZHVI.csv")
    )
    train(data_path)

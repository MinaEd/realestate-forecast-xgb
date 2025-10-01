import mlflow
from mlflow.tracking import MlflowClient


def register_and_manage_model(run_id: str, exp_id: str, model_name: str, version: int):
    client = MlflowClient()

    model_uri = f"runs:/{run_id}/model"
    print(f"Loading model from {model_uri}")
    model = mlflow.pyfunc.load_model(model_uri)

    client.set_tag(run_id, "project", "RealEstate Forecasting")
    client.set_tag(run_id, "team", "AI-Research")
    client.set_tag(run_id, "experiment_id", exp_id)

    client.update_registered_model(
        name=model_name,
        description="Real Estate Price Prediction Model using XGBoost + MLflow"
    )


    client.update_model_version(
        name=model_name,
        version=version,
        description="Version 3 - trained with latest data and hyperparameters"
    )


    client.set_registered_model_alias(model_name, "champion", version)
    client.set_registered_model_alias(model_name, "production", version)

    print(f"✅ Model {model_name} v{version} updated with tags, description, and aliases.")

    return model


if __name__ == "__main__":
    run_id = "4239a3db25a1467f8605368803a37030"
    exp_id = "576424315637383893"
    model_name = "RealEstateXGB"
    version = 3

    model = register_and_manage_model(run_id, exp_id, model_name, version)

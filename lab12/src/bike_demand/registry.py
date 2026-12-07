import mlflow
from mlflow.exceptions import MlflowException
from sklearn.metrics import mean_absolute_error

from bike_demand.data import load_xy

MODEL_NAME = "bike-demand"
CHAMPION = "champion"  # alias of the model version currently used in production


def evaluate_champion(test_path: str) -> float | None:
    """Evaluate current production model on a test set, return its MAE.

    Returns None if there is no production model yet.
    """
    try:
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    except MlflowException:
        print("There is no champion model yet")
        return None

    X_test, y_test = load_xy(test_path)
    test_mae = float(mean_absolute_error(y_test, model.predict(X_test)))
    print(f"Champion: test MAE {test_mae:.2f}")
    return test_mae


def promote(model_uri: str) -> int:
    """Register a model as a new version and make it the production model.

    Returns the new model version number.
    """
    version = mlflow.register_model(model_uri, MODEL_NAME)
    mlflow.MlflowClient().set_registered_model_alias(
        MODEL_NAME, CHAMPION, version.version
    )
    print(f"Model version {version.version} is the new champion")
    return int(version.version)

import mlflow
import skops.io
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bike_demand.data import load_xy

EXPERIMENT_NAME = "bike-demand"
CATEGORICAL_FEATURES = ["hour", "day_of_week", "month", "weather"]


def _ridge():
    preprocessing = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        remainder=StandardScaler(),
    )
    return make_pipeline(preprocessing, Ridge(alpha=1.0))


MODELS = {
    "ridge": _ridge,
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=100, min_samples_leaf=3, n_jobs=2, random_state=0
    ),
    "gradient_boosting": lambda: HistGradientBoostingRegressor(random_state=0),
}


def train_model(
    model_name: str, train_path: str, test_path: str, run_name: str
) -> dict:
    """Train a model, evaluate it, and log everything to MLflow.

    Returns a small dictionary describing the result. The model itself is
    stored in MLflow, and identified by `model_uri`.
    """
    X_train, y_train = load_xy(train_path)
    X_test, y_test = load_xy(test_path)

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=run_name) as run:
        model = MODELS[model_name]()
        model.fit(X_train, y_train)
        test_mae = float(mean_absolute_error(y_test, model.predict(X_test)))

        mlflow.log_params(
            {
                "model_name": model_name,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "test_path": test_path,
            }
        )
        mlflow.log_metric("test_mae", test_mae)
        # Models are saved in the secure skops format, which loads only the types
        # that we explicitly trust: here, the types used by the model we just trained.
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(5),
            skops_trusted_types=skops.io.get_untrusted_types(
                data=skops.io.dumps(model)
            ),
        )

    print(f"{model_name}: test MAE {test_mae:.2f}")
    return {
        "model_name": model_name,
        "test_mae": test_mae,
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
    }

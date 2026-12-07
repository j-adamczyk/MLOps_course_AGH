"""Example DAG: checks that all parts of the lab environment work together.

It is also a cheat sheet of the TaskFlow API used in the rest of the lab.
"""

from datetime import timedelta

from airflow.sdk import dag, task

# Isolated environment for ML code. Airflow creates it with uv on the first run,
# and then reuses it from the cache shared by all workers.
ML_ENV = {
    "requirements": ["mlflow==3.18.0", "polars==2.2.0", "scikit-learn==1.9.1"],
    "system_site_packages": False,  # do not see any packages of Airflow environment
    "expect_airflow": False,  # and so Airflow itself is also not available there
    "venv_cache_path": "/opt/airflow/venv-cache",
}


@task(retries=2, retry_delay=timedelta(seconds=10))
def check_source_database() -> dict:
    # Imports of heavier libraries go INSIDE tasks: this file is parsed by Airflow
    # every few seconds, and top-level code runs each time.
    from airflow.providers.postgres.hooks.postgres import PostgresHook

    # Hook = client for an external system, configured by an Airflow connection.
    # No hosts or passwords in the code.
    hook = PostgresHook(postgres_conn_id="bikes_db")
    rows, first, last = hook.get_first("SELECT count(*), min(ts), max(ts) FROM rentals")
    print(f"Table 'rentals' has {rows} rows, from {first} to {last}")

    # Return value is saved as XCom in Airflow database: keep it small!
    return {"rows": rows, "first": str(first), "last": str(last)}


@task
def check_data_lake() -> list[str]:
    from airflow.providers.amazon.aws.hooks.s3 import S3Hook

    hook = S3Hook(aws_conn_id="aws_default")
    hook.load_string(
        "hello", key="smoke_test/hello.txt", bucket_name="datalake", replace=True
    )
    return hook.list_keys(bucket_name="datalake", prefix="smoke_test/")


@task
def airflow_environment() -> dict:
    import importlib.util
    import sys

    return {
        "python": sys.executable,
        "mlflow": "installed"
        if importlib.util.find_spec("mlflow")
        else "not installed",
    }


@task.virtualenv(**ML_ENV)
def ml_environment() -> dict:
    # This function runs in a separate process, using a separate virtual environment.
    # Its source code is copied there, so it cannot use anything defined outside
    # of it: all imports must be inside. Arguments and the return value are pickled.
    import sys

    import mlflow

    experiments = mlflow.search_experiments()
    print(f"MLflow at {mlflow.get_tracking_uri()} has {len(experiments)} experiment(s)")

    return {
        "python": sys.executable,
        "mlflow": mlflow.__version__,
    }


@task
def summary(source: dict, files: list[str], airflow_env: dict, ml_env: dict) -> None:
    print(f"Source database: {source}")
    print(f"Files in data lake: {files}")
    print(f"Airflow environment: {airflow_env}")
    print(f"ML environment: {ml_env}")


@dag(schedule=None, tags=["example"])
def smoke_test():
    # Calling tasks does not run them, it only builds the graph. Passing the
    # result of one task to another creates a dependency and passes XCom.
    # The first four tasks are independent, so they run in parallel.
    summary(
        source=check_source_database(),
        files=check_data_lake(),
        airflow_env=airflow_environment(),
        ml_env=ml_environment(),
    )


smoke_test()

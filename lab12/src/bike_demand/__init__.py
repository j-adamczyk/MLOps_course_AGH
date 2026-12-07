"""ML code for bike rentals demand forecasting.

This is a regular Python package, which knows nothing about Airflow: you can
run and test it from a notebook, a script, or a pipeline. Airflow DAGs only
orchestrate calls to these functions.

It requires the ML environment (Polars, scikit-learn, MLflow), and is configured
with environment variables: `MLFLOW_TRACKING_URI` and the standard `AWS_*` ones.
"""

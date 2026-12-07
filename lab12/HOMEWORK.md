# Laboratory 12 homework

In the lab, you orchestrated code written by someone else. Now you will build ML pipelines
from scratch, for a larger dataset: NYC yellow taxi trips. We continue the task from the Polars
lab homework, i.e. forecasting the daily number of taxi rides, and you can reuse your code from there.

Use the Docker Compose deployment from the lab, extending it where necessary. All rules from the lab
apply: tasks are idempotent and use data intervals, XCom carries only small values and references,
Airflow environment has no additional libraries, and there are no credentials in the code.

Each part is worth 1 point.

**Data pipeline**, DAG running every month:

1. Download [trip data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) for the month
   of the data interval and save the Parquet file in S3. Use readable paths, partitioned by month.
   Downloads fail from time to time, so set retries and a timeout appropriately.
2. Process the data with Polars, in an isolated virtual environment. Clean the data, and aggregate
   it to one row per day, with the total number of rides as the target, and at least 5 features
   of your choice. Save the result in S3.
3. Validate the processed data before other pipelines can use it, following the write-audit-publish
   pattern. Design at least 5 checks. Note that raw files contain some rides with dates outside
   of the given month.
4. Run a backfill for at least 6 consecutive months, up to 12, depending on your hardware. Limit
   the number of concurrent runs, so that downloading and processing fits in memory.

**Training pipeline**, DAG running every month:

5. Wait for the data of the given month. Build datasets: the given month for testing, and all
   previous months for training. Make sure that no data from the test month or later is used for training.
6. Train at least 3 different models as parallel tasks, using dynamic task mapping. For at
   least one of them, tune hyperparameters. Do not use test data for tuning.
7. Log all models to MLflow: parameters, mean absolute error (MAE) on the test set, the model
   itself, and information allowing to connect MLflow run with the Airflow DAG run.
8. Select the best model, and compare it with the current production model on the same test set.
   If it is better, register it in MLflow Model Registry and make it the new production model.

**Using the model and operations:**

9. Create a table for predictions in a Postgres database, using an initialization script. Add
   an Airflow connection for it. Create a third DAG, which every month loads the current production
   model, predicts the number of rides for each day of the given month, and saves predictions
   with `PostgresHook`. Each row should contain the date, prediction, model version, and
   the actual number of rides. Rerunning the DAG must not duplicate rows. Make sure that the model
   used for a given month has not seen that month during training.
10. Make pipelines reliable: set default arguments for retries and timeouts, add failure callbacks,
    and write tests for all DAGs with pytest, checking at least import errors and your own
    rules for DAG and task settings.

Along with the code, include screenshots of:

1. Graphs of all DAGs.
2. Lists of DAG runs after backfills.
3. Files in S3.
4. MLflow experiment and registered model versions.
5. Postgres table with predictions.
6. Passing tests.

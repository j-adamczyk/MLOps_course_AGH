# Laboratory 12 instruction

## Introduction

So far, we ran ML code by hand: a notebook, a script, a single command. In production, the same
steps must run regularly, in the right order, on new data, without anyone watching, and when
something breaks, we need to know what, why, and how to rerun only that part. This is the job of
a **workflow orchestrator**. We will use [Apache Airflow](https://airflow.apache.org/), arguably
the most popular open source one.

In this lab you work as an MLOps engineer at a bike sharing company. A data scientist built
a model forecasting the hourly number of bike rentals, and gave you their code as a Python
package (`src/bike_demand`). Your job is not to change the model, but to make it run reliably:

```mermaid
flowchart LR
    DB[(bikes database)] --> E[extract] --> V[validate] --> P[publish]
    P --> S3[(S3 data lake)]
    S3 --> D[build datasets] --> T1[train ridge] & T2[train random forest] & T3[train gradient boosting]
    T1 & T2 & T3 --> B[select best] --> G{better than<br>production?}
    G -- yes --> R[promote in MLflow]
```

The first three steps are the **ingestion pipeline**, the rest is the **training pipeline**.
Both run every month.

## Environment

Airflow is not a single program, but a set of cooperating services. Setting them up is mostly
a one-time DevOps task, so the deployment is already prepared in `compose.yaml`. Start it:

```bash
docker compose up -d
```

The first start downloads a few GB of images. When it finishes, you have:

| Service                 | Role                                                                      | Address                                                                    |
|-------------------------|---------------------------------------------------------------------------|----------------------------------------------------------------------------|
| `airflow-apiserver`     | Airflow UI and API                                                        | http://localhost:8080, user `airflow`, password `airflow`                  |
| `airflow-scheduler`     | decides which tasks should run now                                        |                                                                            |
| `airflow-dag-processor` | reads pipeline definitions from `dags` directory                          |                                                                            |
| `airflow-worker`        | executes tasks, we can have many of them                                  |                                                                            |
| `airflow-triggerer`     | cheaply waits for external events                                         |                                                                            |
| `valkey`                | message broker, queue of tasks between scheduler and workers              |                                                                            |
| `postgres`              | Airflow metadata database, and also `bikes` database, our data source     |                                                                            |
| `s3`                    | [SeaweedFS](https://github.com/seaweedfs/seaweedfs), S3-compatible object storage, our data lake | http://localhost:9001/files?path=/buckets/datalake, file browser |
| `mlflow`                | experiment tracking and model registry                                    | http://localhost:5001                                                      |

Read through `compose.yaml`. A few decisions there are worth understanding, because they are
what makes an Airflow deployment reasonable:

1. **Executor** decides where tasks run. We use `CeleryExecutor`: scheduler puts tasks on
   a queue, and separate worker processes (possibly on many machines) pick them up. This is
   the classic production setup, next to `KubernetesExecutor`, which starts a pod per task.
   `LocalExecutor`, which runs tasks inside the scheduler, is fine only for small deployments.
2. **Metadata database** is Postgres. Airflow stores there DAG runs, task states, and small
   values passed between tasks. Default SQLite works only for demos.
3. **Configuration** is done with `AIRFLOW__{SECTION}__{KEY}` environment variables, identical
   for all services, so that they can never disagree.
4. **Connections** to external systems are also defined in one place, as `AIRFLOW_CONN_{ID}`
   variables: `bikes_db` and `aws_default`. Pipeline code refers only to those IDs and never
   contains hosts or passwords. Here the values are fake and written in the file. In
   production, they come from
   a [secrets backend](https://airflow.apache.org/docs/apache-airflow/stable/security/secrets/secrets-backend/index.html),
   like AWS Secrets Manager.
5. **Image version** is pinned, and we do not install anything into it. More on that below.

Run the commands below to see the data source. It contains hourly rentals for 2011 and 2012.

```bash
docker compose exec postgres psql -U bikes bikes -c "SELECT * FROM rentals LIMIT 5"
```

To use Airflow CLI, run it inside any Airflow container, e.g.:

```bash
docker compose exec airflow-scheduler airflow dags list
```

## First DAG

Pipeline in Airflow is a **DAG** (directed acyclic graph) of **tasks**, defined in a Python file
in `dags` directory. Open `dags/01_smoke_test.py`, which checks that all parts of our environment
work together. It uses [TaskFlow API](https://airflow.apache.org/docs/apache-airflow/stable/tutorial/taskflow.html),
where tasks are Python functions with `@task` decorator.

In Airflow UI, open `smoke_test` DAG, turn it on with the toggle (new DAGs are paused), and
run it with Trigger button. Look at the graph, and then at the logs and XCom values of each task.
The first run takes about a minute, because `ml_environment` task prepares its environment.
Trigger the DAG again and compare the duration.

The file shows a few rules, which you should follow in all your DAGs:

1. **DAG file is not a script.** Airflow imports it every 30 seconds to detect changes, so all
   top-level code runs constantly. No heavy imports, database queries or API calls outside of task
   functions. Calling a task function inside `@dag` function also does not run it, it only
   builds the graph.
2. **Tasks are isolated.** Each one runs as a separate process, maybe on a different machine,
   maybe hours after the previous one. They cannot share variables or local files.
3. **XCom is for small values.** Return value of a task is saved in the metadata database
   and passed to downstream tasks as **XCom**. This is good for a file path, a row count,
   or a metric, and terrible for a DataFrame. Data goes to a storage, and XCom carries only
   a reference to it.
4. **Use [hooks](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/connections.html#hooks)
   for external systems.** `PostgresHook` and `S3Hook` take credentials from Airflow connections.
5. **Keep heavy libraries out of the Airflow environment.** Airflow itself has hundreds of
   dependencies, and installing ML libraries next to them ends in version conflicts and
   breaks either Airflow or the model. In `smoke_test`, the value returned by `airflow_environment`
   task shows that MLflow is not even installed there. Tasks which need ML libraries use
   `@task.virtualenv`: Airflow creates a separate virtual environment with the given
   requirements, runs the function there, and brings back the result. We configured it to
   use `uv`, with a cache shared by all workers, which is why the second run was fast.
   Note that this isolates only the libraries, not the resources. We will come back to this
   in the section about the training pipeline.

## Ingestion pipeline

Every month, we want to copy new rentals from the database to the data lake, as a Parquet file.
The training pipeline will read data only from there, and never from the production database.

Since nobody inspects data in an automated pipeline, the pipeline has to do it itself. We will use
a simple pattern known as **write-audit-publish**: save the new data to a staging area, validate it,
and only then copy it to the place where other pipelines read from.

### Exercise 1 (1 point)

Create `dags/02_bike_ingest.py` with DAG `bike_ingest`, with three tasks:

1. `extract`
   - reads from `rentals` table rows with `ts` inside the **data interval** of the run,
     i.e. `data_interval_start <= ts < data_interval_end`
   - saves them as Parquet to `staging/rentals/month=YYYY-MM/data.parquet` in `datalake` bucket
   - returns the S3 key
2. `validate`
   - reads the file from the key returned by `extract`
   - raises an exception if there are: no rows, missing values, duplicated timestamps,
     timestamps outside the data interval, negative `rentals`, or rows where
     `casual + registered != rentals`
   - returns the same key
3. `publish`
   - copies the file to `raw/rentals/month=YYYY-MM/data.parquet`

Use this DAG definition, which is explained in the next section:

```python
from datetime import datetime

from airflow.sdk import dag, task
from airflow.timetables.interval import CronDataIntervalTimetable


@dag(
    schedule=CronDataIntervalTimetable("0 0 1 * *", timezone="UTC"),  # monthly
    start_date=datetime(2011, 1, 1),
    end_date=datetime(2013, 1, 1),
    catchup=False,
    max_active_runs=4,
    tags=["bikes"],
)
def bike_ingest():
    ...


bike_ingest()
```

Hints:

- To get the data interval, add arguments with those names and default `None` to the task
  function, e.g. `def extract(data_interval_start=None, data_interval_end=None)`. Airflow fills
  them in with [Pendulum](https://pendulum.eustace.io/) datetimes. The same works for
  [other context variables](https://airflow.apache.org/docs/apache-airflow/stable/templates-ref.html#variables).
- `PostgresHook(postgres_conn_id="bikes_db").get_df(sql, parameters={...})` returns Pandas
  DataFrame. Use `%(name)s` placeholders in SQL, never string formatting.
- `S3Hook(aws_conn_id="aws_default")` has `load_file_obj()`, `get_key()` and `copy_object()` methods.
  When uploading, pass `replace=True`.
- Pandas and PyArrow are available in the Airflow image, so you do not need a virtual environment here.
  `df.to_parquet()` and `pd.read_parquet()` work with `io.BytesIO` buffers.
- Timestamps in the table have no time zone, so compare them with `data_interval_start.naive()`.

When you save the file, the DAG appears in UI within half a minute. If it does not, there is
probably an error in the file. It is shown in UI as "Dag Import Errors", and by the command:

```bash
docker compose exec airflow-scheduler airflow dags list-import-errors
```

Turn the DAG on, and run it for January 2011:

```bash
docker compose exec airflow-scheduler airflow backfill create \
  --dag-id bike_ingest --from-date 2011-01-01 --to-date 2011-01-31
```

Check the result in SeaweedFS file browser, or list files from the command line:

```bash
docker compose run --rm aws s3 ls --recursive s3://datalake
```

## Scheduling, backfills, idempotency

`schedule` parameter decides when a DAG runs. It can be a time-based
[timetable](https://airflow.apache.org/docs/apache-airflow/stable/authoring-and-scheduling/timetable.html),
like above, [an asset](https://airflow.apache.org/docs/apache-airflow/stable/authoring-and-scheduling/asset-scheduling.html)
(run when another pipeline updates given data), or `None` (run only when triggered).

Pipelines processing data in batches work with **data intervals**. A monthly run for January
processes data from January, so it can start only when January is over: the run with data
interval from `2011-01-01` to `2011-02-01` starts on `2011-02-01`. Start of the interval is
called **logical date**. Things to watch out for:

1. **Never use current time in a task.** `datetime.now()` makes the result depend on when
   the task happened to run. A retry next day, or a rerun next year, would process different data.
   Everything should be derived from the data interval.
2. **Timetable must be explicit.** Since Airflow 3, cron expression given as a string, like
   `schedule="@monthly"`, creates runs with data interval of zero length, where
   `data_interval_start == data_interval_end`. This is why we use `CronDataIntervalTimetable`.
3. **Manually triggered runs get data interval based on the current date.** Here it would
   be the previous month, for which we have no data. For historical periods use backfills.
4. **Tasks must be idempotent.** Running a task twice for the same data interval must give
   the same result as running it once. Tasks are run again all the time: automatic retries,
   reruns after fixing a bug, backfills. Our `extract` overwrites a file whose name depends only on
   the data interval, so it is safe. Appending rows to a file or `INSERT` to a table are not.

When a new DAG is turned on, should it process all the periods from `start_date` until now?
With `catchup=True`, Airflow creates all those runs automatically. This is often
a surprise, e.g. hundreds of runs starting at once, so since Airflow 3 it is off by default.
[Backfill](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/backfill.html)
does the same explicitly, for a given range of dates, with a limit of concurrent runs.
You can create it from CLI, like before, or from UI (Trigger button, Run Backfill option).
This is how we get historical data for ML: write a pipeline for one period, and backfill it.

### Exercise 2 (1 point)

1. Run a backfill of `bike_ingest` for the whole range of our data, 2011-01-01 to 2012-12-31.
   Note that a DAG can have only one backfill running at a time.
2. **One of the runs will fail.** This is intended: there is a data quality problem planted
   in the source database, and your validation should detect it. If all runs succeeded, then
   your `validate` task does not check everything from exercise 1.
3. Find out what is wrong, using the task logs in UI. Note which tasks of that run have been
   executed, and what is in `raw/` area of the data lake for that month.
4. Fix the problem in `extract` task. We cannot fix the source database, it belongs to another team.
5. Rerun only the failed run. Either clear the failed task in UI (select it and use Clear button),
   or create the backfill again with `--reprocess-behavior failed` option.
6. Check that you have 24 files in `raw/rentals/`.
7. Check idempotency: note the size of the file for any month, clear the whole run for that
   month in UI, and wait until it finishes. The file should be replaced by an identical one.

Hint: run IDs of backfill runs contain the date when the run would normally start, i.e.
the end of data interval. Run `backfill__2011-10-01` processes September. Look at the
data interval of the run to avoid confusion.

## Training pipeline

The data scientist's package `src/bike_demand` is mounted in Airflow containers and importable
in tasks. It reads data from the data lake and logs to MLflow, and gets their addresses and
credentials from environment variables, so you do not need to configure anything. You need three modules:

| Function                                                                          | What it does                                                                                                                                                             |
|-----------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `bike_demand.data.build_datasets(test_start, test_end)`                           | Builds test set from period `[test_start, test_end)` and training set from all data **before** `test_start`. Dates are strings like `"2012-01-01"`. Returns a dictionary with paths `"train"` and `"test"`. |
| `bike_demand.training.train_model(model_name, train_path, test_path, run_name)`   | Trains `"ridge"`, `"random_forest"` or `"gradient_boosting"`, logs it to MLflow. Returns a dictionary with `"model_name"`, `"test_mae"`, `"model_uri"`.                    |
| `bike_demand.registry.evaluate_champion(test_path)`                               | Returns MAE of the current production model on the test set, or `None` if there is no production model.                                                                  |
| `bike_demand.registry.promote(model_uri)`                                         | Registers the model in MLflow Model Registry and marks it as the production one, with `champion` alias. Returns the version number.                                       |

This code needs Polars, scikit-learn and MLflow, so it must run in a virtual environment.
Copy `ML_ENV` configuration from `01_smoke_test.py`. A task is then a thin wrapper:

```python
@task.virtualenv(**ML_ENV)
def build_datasets(test_start: str, test_end: str) -> dict:
    from bike_demand.data import build_datasets

    return build_datasets(test_start, test_end)
```

Such a function is copied to another Python interpreter, where Airflow is not installed. Hence:

- imports must be inside the function, and it cannot use anything defined outside of it
- it cannot receive Airflow context variables as arguments. Instead, pass values as strings with
  [Jinja templates](https://airflow.apache.org/docs/apache-airflow/stable/templates-ref.html),
  which Airflow renders before running the task:

```python
datasets = build_datasets(
    test_start="{{ data_interval_start | ds }}",  # e.g. "2012-01-01"
    test_end="{{ data_interval_end | ds }}",
)
```

### Where does the ML code run?

A virtual environment isolates **libraries, but not resources**. A `@task.virtualenv` task is still
a subprocess of the Airflow worker which picked it up, so the training uses CPU and memory of that
worker. Other Airflow services (scheduler, API server) are not affected, but other tasks on the
same worker are: a worker limits the number of running tasks, not their memory, so one heavy training
can crash the worker along with everything else running there. Our models train in a few seconds
on a few thousand rows, so this is fine here. It would not be for a model training for hours or
requiring a GPU. The options, from the simplest one:

| Approach                                                       | How it works                                                                                                                     | Limitations                                                                                                     |
|----------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| Virtual environment (`@task.virtualenv`), used in this lab     | Subprocess of the worker, with separate libraries.                                                                               | Shares hardware with the worker, no resource limits.                                                            |
| Dedicated workers, with [Celery queues](https://airflow.apache.org/docs/apache-airflow-providers-celery/stable/celery_executor.html#queues) | Tasks with `queue="ml"` go only to workers started for that queue, e.g. on larger machines.                                      | Routes work to the right hardware, but still without limits for a single task. Those machines also run all the time. |
| Container (`DockerOperator`, `@task.docker`)                   | Task runs in its own container, from an image with ML code. It gets memory and CPU limits, GPU, and its own system libraries.    | Workers need access to a Docker daemon, and an image has to be built and versioned. Still a single machine.     |
| Kubernetes (`KubernetesPodOperator`, or `KubernetesExecutor`)  | Each task is a separate pod, with its own image and requested resources. Cluster adds and removes machines as needed.            | Requires a Kubernetes cluster.                                                                                  |
| External service (SageMaker, AWS Batch, Databricks, Ray etc.)  | Task only submits a job and waits for the result, preferably as a deferrable operator, like our sensor. Airflow does no computation. | Another system to manage and pay for.                                                                           |

The further down the list, the less work is done by Airflow itself. In large deployments, it is
purely an orchestrator: it decides what should run, when, and in what order, and tracks the results,
while the actual computation happens elsewhere. The pipeline structure stays the same in all
cases, only the way of running a single task changes.

Each month, the pipeline evaluates models on the newest month of data, and trains them on
all the previous months. Note how `build_datasets` selects training data: **before the test period**,
not "everything in the data lake". During a backfill, the run for January 2012 executes when
the lake already contains the whole 2012. Reading everything would train the model on the future,
and its evaluation would be worthless. This is the most common ML bug in backfilled pipelines.

### Exercise 3 (1 point)

Create `dags/03_bike_training.py` with DAG `bike_training`. Use the same schedule as for ingestion,
but with start date `2011-04-01`, so that the first run has 3 months of training data. Tasks:

1. `wait_for_data` - both DAGs start at the same moment, so training must wait until ingestion
   publishes the test month. A task which waits for a condition is called
   a [sensor](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/sensors.html):

   ```python
   from airflow.providers.amazon.aws.sensors.s3 import S3KeySensor

   wait_for_data = S3KeySensor(
       task_id="wait_for_data",
       bucket_name="datalake",
       bucket_key="raw/rentals/month={{ data_interval_start.strftime('%Y-%m') }}/data.parquet",
       aws_conn_id="aws_default",
       deferrable=True,  # wait in the triggerer, do not block a worker
       poke_interval=30,
       timeout=60 * 60,
   )
   ```

   This is a classic operator, not a TaskFlow function. To set dependency between
   tasks which do not pass data to each other, use `>>`, e.g. `wait_for_data >> datasets`.
2. `build_datasets` - shown above.
3. `train` - calls `train_model` and returns its result. It should run three times in parallel, once for
   each model. Use [dynamic task mapping](https://airflow.apache.org/docs/apache-airflow/stable/authoring-and-scheduling/dynamic-task-mapping.html):
   `train.partial(...)` sets arguments common for all copies of the task, and `.expand(model_name=[...])`
   creates a copy for each element of the list. Set `run_name` so that it contains the test month and model name.
4. `select_best` - gets a list with results of all `train` tasks, and returns the one with
   the lowest `test_mae`. This is plain Python, it does not need a virtual environment.

Turn the DAG on and run a backfill just for April 2011. Then open MLflow, and see the runs
in `bike-demand` experiment. Note how little goes through XCom: paths, names and one number per model.

### Exercise 4 (1 point)

Training a model every month is not enough, something has to decide if the new model should
replace the one in production. We will promote the new model only if it is better than
the current one **on the same test data**, which is the newest month, unseen by both models.

1. Add tasks:
   - `evaluate_champion` - calls the function with the same name
   - `is_better_than_champion` - compares the result of `select_best` with MAE of the champion.
     Use [`@task.short_circuit`](https://airflow.apache.org/docs/apache-airflow-providers-standard/stable/operators/python.html#shortcircuitoperator):
     when such a task returns `False`, all downstream tasks are skipped. Remember that
     there is no champion in the first run.
   - `promote` - runs after `is_better_than_champion`, calls `promote` with the best model.
2. Each run reads and may change the champion, so two runs executing at the same time, or in
   the wrong order, would compare with a wrong model. Set `max_active_runs=1` in the DAG.
3. Run a backfill for the remaining months, from 2011-05-01 to 2012-12-31. Add
   `--max-active-runs 1`, as backfills have a separate limit. It takes a few minutes.
4. In the meantime, watch the runs in Airflow UI, and models appearing in MLflow
   (Model registry tab, `bike-demand` model).
5. In which months was the new model not promoted? What is the final version of the champion?

Compare test MAE of models across months in MLflow. Error keeps changing, as the number of rentals
grows and changes with seasons. This is why this model has to be retrained regularly, and why we
automated it.

## Reliable pipelines

Pipelines run unattended, so we must assume that everything fails at some point: database
is restarting, network drops, worker runs out of memory, or someone commits a typo.

Parameters common for all tasks in a DAG are set
with [`default_args`](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html#default-arguments).
The most important ones are:

- `retries`, `retry_delay`, `retry_exponential_backoff` - most failures of tasks which talk to external
  systems are temporary, and retrying after a while fixes them. Note that the default `retry_delay`
  is 5 minutes.
- `execution_timeout` - a hanging task otherwise blocks a worker slot, and the whole pipeline, forever.
- `on_failure_callback` - function called when a task fails. A failure nobody knows about is
  the worst kind. In production, we would use a ready notifier for
  [Slack](https://airflow.apache.org/docs/apache-airflow-providers-slack/stable/notifications/index.html),
  email, PagerDuty etc.

DAGs are code, so they should be tested like code, before they reach production. The cheapest
and most valuable test just loads all DAG files, without any Airflow services running:

```python
from airflow.dag_processing.dagbag import DagBag


def test_dags_import_without_errors():
    dag_bag = DagBag(dag_folder="dags")
    assert dag_bag.import_errors == {}
    assert "bike_ingest" in dag_bag.dags
```

It catches syntax errors, missing imports, cycles and duplicated task IDs. `dag_bag.dags` contains
DAG objects, where you can check also your own rules, using e.g. `dag.tasks`, `dag.max_active_runs`,
`task.retries`, `task.upstream_task_ids`.

### Exercise 5 (1 point)

1. In both DAGs, add `default_args` with 2 retries, 10 seconds of retry delay with exponential backoff,
   and 5 minutes of execution timeout.
2. Retrying `validate` makes no sense, since the same data will fail again. Set `retries=0` for this task.
3. Write a function `alert_on_failure(context)`, which prints a message with DAG ID, task ID and
   data interval of the failed task. Add it as a failure callback of all tasks. `context["ti"]`
   is the task instance, other keys are the same as context variables used before.
4. Create local environment with `uv sync`. Create `tests/test_dags.py`, and write tests which check that:
   - there are no import errors, and both DAGs exist
   - all tasks, except `validate`, have at least 1 retry
   - all tasks have execution timeout and failure callback
   - `bike_training` has `max_active_runs` equal to 1
5. Run tests with `uv run pytest`. Then break something on purpose, e.g. remove an import or
   misspell a task argument, and check that tests detect it.
6. Check how a failure looks like. Temporarily change the table name in the SQL query to a wrong one,
   and run a backfill for a single month with `--reprocess-behavior completed` option, which reruns
   also successful runs. Watch the retries of `extract` task in UI, with growing delays, and find
   the alert in the log of its last attempt. Then restore the query, and rerun the failed run.

Such tests are a natural part of a CI/CD pipeline, like the one from the previous lab: DAGs
are tested on every pull request, and deployed to Airflow after merging.

## Cleaning up

To stop everything, but keep the data:

```bash
docker compose down
```

To also remove all data (databases, data lake, models, cached environments), add `-v` option.

## Grading [5 points]

Each exercise is worth 1 point. For each one, include code and, where relevant, screenshots from Airflow UI.

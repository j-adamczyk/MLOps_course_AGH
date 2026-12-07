# Lab 12 - ML pipelines

This lab concerns building ML pipelines: automated, scheduled and reliable workflows for
gathering data and training models. We will use Apache Airflow for this purpose, as
arguably the most popular workflow orchestrator, and build pipelines that ingest data,
train models, and decide which model goes to production.

**Learning plan**
1. Airflow deployment
   - Airflow services, executors
   - configuration, connections
2. Data pipelines
   - DAGs, tasks, TaskFlow API, XComs, hooks
   - data validation, write-audit-publish pattern
   - scheduling, data intervals, backfills
   - idempotency
3. ML pipelines
   - isolating ML dependencies with virtual environments
   - sensors, dynamic task mapping
   - point-in-time correct training data
   - experiment tracking and model registry with MLflow
   - automated model promotion
4. Reliability
   - retries, timeouts, alerts
   - testing DAGs

**Necessary software**
- [Docker and Docker Compose](https://docs.docker.com/engine/install/), 
  also [see those post-installation notes](https://docs.docker.com/engine/install/linux-postinstall/)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

Everything runs in Docker Compose. You need about 4 GB of free RAM and 6 GB of disk space.
Local `uv` environment is used only for code completion in IDE and for running tests,
install it with `uv sync`.

**Lab**

See [lab instruction](LAB_INSTRUCTION.md). Laboratory is worth 5 points.

**Homework**

See [homework instruction](HOMEWORK.md). Homework is worth 10 points.

**Files**

- `compose.yaml` - Airflow deployment, with all other necessary services
- `dags` - Airflow pipelines, you will work mostly here
- `src/bike_demand` - ML code used by pipelines in the lab, you do not need to modify it
- `data`, `docker`, `scripts` - data and initialization of the source database

**Data**

In the lab, we will be using [Bike Sharing dataset](https://doi.org/10.24432/C5W894)
(Fanaee-T, 2013, CC BY 4.0), with hourly counts of rented bikes in Washington D.C. in 2011
and 2012, along with weather information. It is already in the repository.

In the homework, we will be using [New York City yellow taxis](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
data about the trips of taxis in NYC.

import datetime

import polars as pl

# Layout of the data lake. Raw data is written by the ingestion pipeline,
# one Parquet file per month.
RAW_DATA = "s3://datalake/raw/rentals/month=*/data.parquet"
DATASETS = "s3://datalake/datasets"

TARGET = "rentals"
FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "holiday",
    "workingday",
    "weather",
    "temperature",
    "humidity",
    "windspeed",
]
# "casual" and "registered" columns are not features: they sum up to the target,
# so using them would be a data leakage.


def extract_features(df: pl.LazyFrame) -> pl.LazyFrame:
    return df.with_columns(
        hour=pl.col("ts").dt.hour(),
        day_of_week=pl.col("ts").dt.weekday(),
        month=pl.col("ts").dt.month(),
    ).select("ts", *FEATURES, TARGET)


def build_datasets(test_start: str, test_end: str) -> dict:
    """Create training and test sets for a model evaluated on a given period.

    Test set is the period [test_start, test_end), training set is all data
    BEFORE test_start. Dates are ISO strings, e.g. "2012-01-01".

    Note that we never use "all the data that we have": the data lake may contain
    data newer than the test period (e.g. when we rerun an old pipeline run),
    and training on it would be a data leakage from the future.
    """
    start = datetime.date.fromisoformat(test_start)
    end = datetime.date.fromisoformat(test_end)

    df = extract_features(pl.scan_parquet(RAW_DATA))
    train = df.filter(pl.col("ts") < start).collect()
    test = df.filter((pl.col("ts") >= start) & (pl.col("ts") < end)).collect()

    if train.is_empty() or test.is_empty():
        raise ValueError(
            f"Empty dataset for test period {test_start} - {test_end}: "
            f"{len(train)} training rows, {len(test)} test rows"
        )

    # deterministic location, so rerunning the task overwrites its previous results
    location = f"{DATASETS}/test_month={start:%Y-%m}"
    train.write_parquet(f"{location}/train.parquet")
    test.write_parquet(f"{location}/test.parquet")

    # we return only the references to data and small metadata, not the data itself
    return {
        "train": f"{location}/train.parquet",
        "test": f"{location}/test.parquet",
        "train_rows": len(train),
        "test_rows": len(test),
    }


def load_xy(path: str):
    df = pl.read_parquet(path)
    return df.select(FEATURES).to_pandas(), df[TARGET].to_numpy()

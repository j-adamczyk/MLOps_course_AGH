"""Semantic search over recent arXiv papers: model2vec embeds the query, DuckDB ranks the papers.

Configuration comes from environment variables, so the same image runs locally and on ECS:
- MODEL_ID, MODEL_REVISION - the embedding model on the Hugging Face Hub, downloaded at startup
- INDEX_URI - `index.parquet` built by prepare_index.py: a local path or s3://bucket/key
- APP_VERSION - shown by /version, set when the image is built

Run locally: `uvicorn main:app --app-dir app --port 8000`.
"""

import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import boto3
import duckdb
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from huggingface_hub import snapshot_download
from model2vec import StaticModel

MODEL_ID = os.environ.get("MODEL_ID", "minishlab/blink-8M")
MODEL_REVISION = os.environ.get("MODEL_REVISION", "593ed556e9a417e80b3b251a28ba8f412bed026e")
INDEX_URI = os.environ.get("INDEX_URI", str(Path(__file__).parent / "data" / "index.parquet"))
APP_VERSION = os.environ.get("APP_VERSION", "dev")
# the model repo also has an ONNX copy of the weights, model2vec needs only these files
MODEL_FILES = ["*.json", "*.safetensors", "*.txt"]

state: dict[str, Any] = {}


def log(event: str, **fields: Any) -> None:
    # one JSON object per line: CloudWatch Logs Insights discovers the fields on its own
    print(json.dumps({"event": event, **fields}), flush=True)


def fetch_index(uri: str) -> Path:
    if not uri.startswith("s3://"):
        return Path(uri)
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    local_path = Path("/tmp/index.parquet")
    # on ECS, boto3 gets temporary credentials of the task role automatically
    boto3.client("s3").download_file(bucket, key, str(local_path))
    return local_path


def load_index(path: Path) -> tuple[duckdb.DuckDBPyConnection, int, dict[str, str]]:
    con = duckdb.connect()
    source = str(path).replace("'", "''")
    metadata = dict(con.execute(f"SELECT decode(key), decode(value) FROM parquet_kv_metadata('{source}')").fetchall())
    dim = con.execute(f"SELECT len(embedding) FROM read_parquet('{source}') LIMIT 1").fetchone()[0]
    # Parquet stores vectors as lists, array_cosine_similarity works on the fixed-size ARRAY type;
    # abstracts stay on disk, the search needs only ids, titles and vectors in memory
    con.execute(
        f"""
        CREATE TABLE papers AS
        SELECT id, title, categories, published, embedding::FLOAT[{dim}] AS embedding
        FROM read_parquet('{source}')
        """
    )
    return con, dim, metadata


def check_model_matches_index(metadata: dict[str, str], model_dim: int, index_dim: int) -> None:
    built_with = (metadata.get("model_id"), metadata.get("model_revision"))
    if built_with != (MODEL_ID, MODEL_REVISION) or model_dim != index_dim:
        raise RuntimeError(
            f"the index was built with {built_with[0]}@{built_with[1]} ({index_dim} dims), "
            f"but the app loads {MODEL_ID}@{MODEL_REVISION} ({model_dim} dims)"
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    start = time.perf_counter()
    model_path = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=MODEL_FILES)
    model = StaticModel.from_pretrained(model_path)
    model_seconds = time.perf_counter() - start

    start = time.perf_counter()
    con, index_dim, metadata = load_index(fetch_index(INDEX_URI))
    index_seconds = time.perf_counter() - start

    model_dim = len(model.encode(["dimension check"])[0])
    try:
        check_model_matches_index(metadata, model_dim, index_dim)
    except RuntimeError as error:
        log("startup_failed", error=str(error))
        raise

    papers = con.execute("SELECT count(*) FROM papers").fetchone()[0]
    state.update(model=model, con=con, dim=index_dim, papers=papers, index_built_at=metadata.get("built_at"))
    log(
        "startup",
        version=APP_VERSION,
        model_seconds=round(model_seconds, 2),
        index_seconds=round(index_seconds, 2),
        papers=papers,
    )
    yield
    con.close()


app = FastAPI(title="arXiv search", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    # the app starts serving only after the model and the index are loaded, so reaching this means ready
    return {"status": "ok"}


@app.get("/version")
def version() -> dict[str, Any]:
    return {
        "version": APP_VERSION,
        "model": f"{MODEL_ID}@{MODEL_REVISION[:8]}",
        "papers": state["papers"],
        "index_built_at": state["index_built_at"],
    }


@app.get("/search")
def search(
    q: Annotated[str, Query(min_length=1, max_length=500, description="what to search for")],
    k: Annotated[int, Query(ge=1, le=20, description="number of results")] = 5,
    category: Annotated[str | None, Query(max_length=20, description="arXiv category, e.g. cs.CL")] = None,
    since: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}$", description="first month, e.g. 2026-01")] = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    vector = state["model"].encode([q])[0]
    if not np.any(vector):
        raise HTTPException(status_code=422, detail="the query has no words the model knows")

    # values go in as query parameters, never pasted into the SQL text
    conditions, params = [], [vector.tolist()]
    if category:
        conditions.append("list_contains(string_split(categories, ' '), ?)")
        params.append(category)
    if since:
        conditions.append("published >= ?")
        params.append(since)
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    cursor = state["con"].cursor()  # one cursor per request, DuckDB connections are not shared between threads
    try:
        rows = cursor.execute(
            f"""
            SELECT id, title, categories, published,
                   array_cosine_similarity(embedding, ?::FLOAT[{state["dim"]}]) AS score
            FROM papers
            {where}
            ORDER BY score DESC
            LIMIT ?
            """,
            [*params, k],
        ).fetchall()
    finally:
        cursor.close()

    took_ms = round((time.perf_counter() - start) * 1000, 2)
    # log the query length, not the query: search terms can be personal data
    log("search", q_chars=len(q), k=k, category=category, since=since, results=len(rows), took_ms=took_ms)
    return {
        "took_ms": took_ms,
        "results": [
            {
                "id": paper_id,
                "title": title,
                "url": f"https://arxiv.org/abs/{paper_id}",
                "published": published,
                "categories": categories,
                "score": round(score, 4),
            }
            for paper_id, title, categories, published, score in rows
        ],
    }

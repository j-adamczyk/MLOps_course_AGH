"""Build the search index: recent arXiv ML papers -> embeddings -> index.parquet.

Run it once on your laptop: `python app/prepare_index.py`. DuckDB reads only the columns we need from one
Parquet file on the Hugging Face Hub, model2vec embeds "title. abstract" of every paper, and DuckDB writes the
result to Parquet, with the model id and revision stored in the file metadata.
"""

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
from huggingface_hub import snapshot_download
from model2vec import StaticModel

# the snapshot is sorted by update date, so the first file holds the most recently updated papers
SOURCE = "hf://datasets/librarian-bots/arxiv-metadata-snapshot/data/train-00000-of-00011.parquet"
CATEGORIES = ["cs.LG", "cs.CL", "cs.AI"]
MODEL_ID = "minishlab/blink-8M"
MODEL_REVISION = "593ed556e9a417e80b3b251a28ba8f412bed026e"
# the repo also has an ONNX copy of the model, model2vec needs only these files
MODEL_FILES = ["*.json", "*.safetensors", "*.txt"]

PAPERS_QUERY = r"""
    SELECT
        id,
        trim(regexp_replace(title, '\s+', ' ', 'g')) AS title,
        trim(regexp_replace(abstract, '\s+', ' ', 'g')) AS abstract,
        categories,
        -- new-style arXiv ids start with the year and month of the first version, e.g. 2604.01234
        '20' || substr(id, 1, 2) || '-' || substr(id, 3, 2) AS published
    FROM read_parquet('{source}')
    WHERE regexp_matches(id, '^2[5-9][01][0-9]\.')
      AND list_has_any(string_split(categories, ' '), ?)
    ORDER BY id DESC
    LIMIT ?
"""


def load_papers(con: duckdb.DuckDBPyConnection, source: str, max_papers: int) -> pa.Table:
    # DuckDB fetches only the selected columns of the remote file, not the whole 284 MB
    query = PAPERS_QUERY.format(source=source.replace("'", "''"))
    return con.sql(query, params=[CATEGORIES, max_papers]).to_arrow_table()


def embed(texts: list[str]) -> np.ndarray:
    model_path = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=MODEL_FILES)
    model = StaticModel.from_pretrained(model_path)
    return model.encode(texts, show_progress_bar=True).astype(np.float32)


def write_index(con: duckdb.DuckDBPyConnection, papers: pa.Table, embeddings: np.ndarray, output: Path) -> None:
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(embeddings.ravel()), embeddings.shape[1])
    # the abstracts were needed only for the embeddings, the API shows titles and links
    index = papers.drop_columns(["abstract"]).append_column("embedding", vectors)
    con.register("papers_with_embeddings", index)
    metadata = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "built_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    kv = ", ".join(f"{key}: '{value}'" for key, value in metadata.items())
    output.parent.mkdir(parents=True, exist_ok=True)
    # the model id and revision travel with the index, so the API can refuse a model that does not match
    con.execute(f"COPY papers_with_embeddings TO '{output}' (FORMAT parquet, COMPRESSION zstd, KV_METADATA {{{kv}}})")


def print_summary(con: duckdb.DuckDBPyConnection, output: Path) -> None:
    papers, first, last = con.execute(
        f"SELECT count(*), min(published), max(published) FROM read_parquet('{output}')"
    ).fetchone()
    print(f"\n{papers} papers published {first} .. {last}, {output.stat().st_size / 1e6:.1f} MB in {output}")
    per_category = con.execute(
        f"""
        SELECT category, count(*) AS papers
        FROM (SELECT unnest(string_split(categories, ' ')) AS category FROM read_parquet('{output}'))
        WHERE category IN (SELECT unnest(?::VARCHAR[]))
        GROUP BY category
        ORDER BY papers DESC
        """,
        [CATEGORIES],
    ).fetchall()
    for category, count in per_category:
        print(f"  {category}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the arXiv search index.")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data" / "index.parquet")
    parser.add_argument("--max-papers", type=int, default=100_000, help="keep at most this many newest papers")
    parser.add_argument("--source", default=SOURCE, help="arXiv metadata Parquet file: hf://, https:// or local")
    args = parser.parse_args()

    con = duckdb.connect()
    start = time.perf_counter()
    papers = load_papers(con, args.source, args.max_papers)
    print(f"Selected {papers.num_rows} papers in {time.perf_counter() - start:.1f} s")

    start = time.perf_counter()
    titles = papers.column("title").to_pylist()
    abstracts = papers.column("abstract").to_pylist()
    embeddings = embed([f"{title}. {abstract}" for title, abstract in zip(titles, abstracts, strict=True)])
    print(f"Embedded them into {embeddings.shape[1]} dimensions in {time.perf_counter() - start:.1f} s")

    write_index(con, papers, embeddings, args.output)
    print_summary(con, args.output)


if __name__ == "__main__":
    main()

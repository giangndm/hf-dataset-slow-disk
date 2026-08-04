"""Process workers that convert prepared Parquet shards into decoded batches."""

from __future__ import annotations

import traceback
from typing import Any

from .dataset import Dataset
from .parquet_preparer import PreparedParquet


def batch_rows(rows: list[dict[str, Any]], columns: list[str]) -> dict[str, list[Any]]:
    """Convert row-oriented records into one column-oriented batch."""
    return {column: [row[column] for row in rows] for column in columns}


def fill_batch_buffer(
    dataset: Dataset,
    prepared_queue: Any,
    result_queue: Any,
    batch_size: int,
) -> None:
    """Consume local Parquet tasks, decode their chunks, and emit batches."""
    try:
        while True:
            prepared: PreparedParquet | None = prepared_queue.get()
            if prepared is None:
                break
            for chunk_index in prepared.chunk_indices:
                rows = dataset._read_chunk(chunk_index, local_path=prepared.local_path)
                for start in range(0, len(rows), batch_size):
                    result_queue.put(("batch", batch_rows(rows[start : start + batch_size], dataset.column_names)))
    except BaseException:
        result_queue.put(("error", traceback.format_exc()))
    finally:
        result_queue.put(("done", None))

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
    reorder_slots: Any,
    expected_sequence: Any,
) -> None:
    """Consume local Parquet tasks, decode their chunks, and emit batches."""
    try:
        while True:
            prepared: PreparedParquet | None = prepared_queue.get()
            if prepared is None:
                break
            for scheduled in prepared.chunks:
                source_index = (
                    dataset._source_for_chunk(scheduled.chunk_index)
                    if getattr(dataset, "_sample_mixing", False)
                    else None
                )
                rows = dataset._read_chunk(
                    scheduled.chunk_index,
                    local_path=prepared.local_path,
                    row_skip=scheduled.skip_rows,
                )
                fragments = 0
                for start in range(0, len(rows), batch_size):
                    payload = batch_rows(rows[start : start + batch_size], dataset.column_names)
                    with expected_sequence.get_lock():
                        uses_reorder_slot = scheduled.sequence != expected_sequence.value
                    if uses_reorder_slot:
                        reorder_slots.acquire()
                    result_queue.put(
                        (
                            "fragment",
                            (
                                scheduled.sequence,
                                fragments,
                                payload,
                                uses_reorder_slot,
                                source_index,
                            ),
                        )
                    )
                    fragments += 1
                result_queue.put(("chunk_done", (scheduled.sequence, fragments)))
    except BaseException:
        result_queue.put(("error", traceback.format_exc()))
    finally:
        result_queue.put(("done", None))

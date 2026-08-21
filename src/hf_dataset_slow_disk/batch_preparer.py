"""Process workers that convert prepared Parquet shards into decoded batches."""

from __future__ import annotations

import traceback
from typing import Any

from .dataset import Dataset
from .parquet_preparer import PreparedParquet


def _acquire_reorder_slot(sequence: int, reorder_slots: Any, expected_sequence: Any) -> bool:
    """Reserve one future-fragment slot unless this sequence becomes expected."""
    while True:
        with expected_sequence.get_lock():
            if sequence == expected_sequence.value:
                return False
        if reorder_slots.acquire(timeout=0.05):
            with expected_sequence.get_lock():
                if sequence == expected_sequence.value:
                    reorder_slots.release()
                    return False
            return True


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
                    if dataset.collate_fn is not None:
                        payload = dataset.collate_fn(payload)
                        if list(payload) != dataset.column_names:
                            raise ValueError(
                                "collate_fn must preserve dataset columns and their order; "
                                f"expected {dataset.column_names!r}, got {list(payload)!r}"
                            )
                        if any(len(values) != len(rows[start : start + batch_size]) for values in payload.values()):
                            raise ValueError("collate_fn must preserve the batch row count")
                    uses_reorder_slot = _acquire_reorder_slot(
                        scheduled.sequence, reorder_slots, expected_sequence
                    )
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


def fill_mixed_batch_buffer(
    dataset: Dataset,
    plan_queue: Any,
    result_queue: Any,
) -> None:
    """Materialize deterministic mixed-batch plans on demand."""
    try:
        while True:
            task = plan_queue.get()
            if task is None:
                return
            sequence, locators = task
            payload = dataset._read_mixed_rows(locators)
            if dataset.collate_fn is not None:
                payload = dataset.collate_fn(payload)
                if list(payload) != dataset.column_names:
                    raise ValueError(
                        "collate_fn must preserve dataset columns and their order; "
                        f"expected {dataset.column_names!r}, got {list(payload)!r}"
                    )
                if any(len(values) != len(locators) for values in payload.values()):
                    raise ValueError("collate_fn must preserve the batch row count")
            result_queue.put(("mixed_batch", (sequence, payload)))
    except BaseException:
        result_queue.put(("error", traceback.format_exc()))

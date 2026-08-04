"""Download-ahead preparation stage for Parquet shards."""

from __future__ import annotations

import queue
import threading
import traceback
from dataclasses import dataclass
from typing import Any

from .dataset import Dataset


@dataclass(frozen=True)
class ScheduledChunk:
    """A chunk's deterministic output position and optional resume offset."""

    sequence: int
    chunk_index: int
    skip_rows: int = 0


@dataclass(frozen=True)
class PreparedParquet:
    """A local Parquet file and the scheduled row groups it contains."""

    local_path: str
    chunks: tuple[ScheduledChunk, ...]


class ParquetPreparer:
    """Keep a bounded number of upcoming Parquet files ready locally."""

    def __init__(
        self,
        dataset: Dataset,
        prepared_queue: Any,
        result_queue: Any,
        *,
        num_consumers: int,
    ) -> None:
        self.dataset = dataset
        self._prepared_queue = prepared_queue
        self._result_queue = result_queue
        self._num_consumers = num_consumers
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="slow-dataset-parquet", daemon=True)

    def start(self) -> None:
        """Start downloading the scheduled Parquet files in the background."""
        self._thread.start()

    def close(self) -> None:
        """Stop download-ahead work and join the background thread."""
        self._stop.set()
        self._thread.join()

    def _put(self, value: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._prepared_queue.put(value, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _put_result(self, value: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._result_queue.put(value, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            for chunks in _group_chunks_by_file(self.dataset):
                if self._stop.is_set():
                    return
                local_path = self.dataset._prepare_chunk(chunks[0].chunk_index)
                if not self._put(PreparedParquet(local_path, chunks)):
                    return
        except BaseException:
            self._put_result(("error", traceback.format_exc()))
        finally:
            for _ in range(self._num_consumers):
                if not self._put(None):
                    return


def _group_chunks_by_file(dataset: Dataset) -> list[tuple[ScheduledChunk, ...]]:
    """Apply resume skipping and group only consecutive chunks by artifact.

    Grouping non-consecutive chunks would change a global schedule such as
    ``A, B, A`` into ``A, A, B``. Repeated artifacts are inexpensive because
    Hugging Face's standard cache resolves later downloads locally.
    """
    groups: list[list[ScheduledChunk]] = []
    current_key: tuple[Any, ...] | None = None
    rows_to_skip = dataset._skip_batches * dataset.batch_size
    source_rows_to_skip = (
        list(dataset._concat_consumed_rows)
        if getattr(dataset, "_sample_mixing", False)
        else None
    )
    sequence = 0
    for chunk_index in dataset._chunk_order:
        chunk = dataset.chunks[chunk_index]
        if source_rows_to_skip is not None:
            source_index = dataset._source_for_chunk(chunk_index)
            chunk_skip = source_rows_to_skip[source_index]
            if chunk_skip >= chunk.rows:
                source_rows_to_skip[source_index] -= chunk.rows
                continue
            source_rows_to_skip[source_index] = 0
        else:
            chunk_skip = rows_to_skip
            if rows_to_skip >= chunk.rows:
                rows_to_skip -= chunk.rows
                continue
        key = dataset._chunk_artifact_key(chunk_index)
        if key != current_key:
            groups.append([])
            current_key = key
        groups[-1].append(ScheduledChunk(sequence, chunk_index, chunk_skip))
        sequence += 1
        rows_to_skip = 0
    return [tuple(group) for group in groups]

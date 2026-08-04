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
            for remote_path, chunks in _group_chunks_by_file(self.dataset):
                if self._stop.is_set():
                    return
                local_path = self.dataset._prepare_parquet(remote_path)
                if not self._put(PreparedParquet(local_path, chunks)):
                    return
        except BaseException:
            self._put_result(("error", traceback.format_exc()))
        finally:
            for _ in range(self._num_consumers):
                if not self._put(None):
                    return


def _group_chunks_by_file(dataset: Dataset) -> list[tuple[str, tuple[ScheduledChunk, ...]]]:
    """Apply resume skipping, then group scheduled chunks by local file."""
    ordered_paths: list[str] = []
    chunks_by_path: dict[str, list[ScheduledChunk]] = {}
    rows_to_skip = dataset._skip_batches * dataset.batch_size
    sequence = 0
    for chunk_index in dataset._chunk_order:
        chunk = dataset.chunks[chunk_index]
        if rows_to_skip >= chunk.rows:
            rows_to_skip -= chunk.rows
            continue
        path = dataset.chunks[chunk_index].path
        if path not in chunks_by_path:
            ordered_paths.append(path)
            chunks_by_path[path] = []
        chunks_by_path[path].append(ScheduledChunk(sequence, chunk_index, rows_to_skip))
        sequence += 1
        rows_to_skip = 0
    return [(path, tuple(chunks_by_path[path])) for path in ordered_paths]

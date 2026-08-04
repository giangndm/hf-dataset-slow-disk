"""Wiring between isolated Parquet preparation and batch preparation stages."""

from __future__ import annotations

import multiprocessing
import queue
from typing import Any, Iterator

from .batch_preparer import fill_batch_buffer
from .dataset import Dataset
from .parquet_preparer import ParquetPreparer


class PrefetchLoader:
    """Wire download-ahead and decode-ahead stages into a blocking batch API."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        batch_size: int,
        num_workers: int,
        buffer_size: int,
        parquet_buffer_size: int,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.buffer_size = buffer_size
        self.parquet_buffer_size = parquet_buffer_size
        self._context = multiprocessing.get_context("spawn")
        self._prepared = self._context.Queue(maxsize=parquet_buffer_size)
        self._results = self._context.Queue(maxsize=buffer_size)
        self._workers: list[Any] = []
        self._finished_workers = 0
        self._closed = False
        self._pending = {column: [] for column in dataset.column_names}

        dataset._clear_sync_cache()
        for worker_index in range(num_workers):
            worker = self._context.Process(
                target=fill_batch_buffer,
                args=(dataset, self._prepared, self._results, batch_size),
                name=f"slow-dataset-batch-{worker_index}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)
        self._parquet = ParquetPreparer(
            dataset,
            self._prepared,
            self._results,
            num_consumers=num_workers,
        )
        self._parquet.start()

    def get(self, timeout: float | None = None) -> dict[str, list[Any]]:
        """Return one full batch, blocking until enough decoded rows exist."""
        while len(self._pending[self.dataset.column_names[0]]) < self.batch_size:
            if self._finished_workers == self.num_workers:
                break
            self._receive(timeout)

        pending_rows = len(self._pending[self.dataset.column_names[0]])
        if pending_rows == 0:
            self.close()
            raise StopIteration
        rows = min(self.batch_size, pending_rows)
        batch = {column: values[:rows] for column, values in self._pending.items()}
        for column in self._pending:
            del self._pending[column][:rows]
        return batch

    def _receive(self, timeout: float | None) -> None:
        while self._finished_workers < self.num_workers:
            try:
                kind, payload = self._results.get(timeout=timeout)
            except queue.Empty:
                raise TimeoutError("Timed out waiting for a prepared batch") from None
            if kind == "batch":
                for column in self._pending:
                    self._pending[column].extend(payload[column])
                return
            if kind == "error":
                self.close()
                raise RuntimeError(f"Background dataset stage failed:\n{payload}")
            self._finished_workers += 1

    def __iter__(self) -> Iterator[dict[str, list[Any]]]:
        while True:
            try:
                yield self.get()
            except StopIteration:
                return

    def close(self) -> None:
        """Stop both pipeline stages and release their queues."""
        if self._closed:
            return
        self._closed = True
        self._parquet.close()
        for worker in self._workers:
            if worker.is_alive():
                worker.terminate()
            worker.join()
        self._prepared.close()
        self._results.close()

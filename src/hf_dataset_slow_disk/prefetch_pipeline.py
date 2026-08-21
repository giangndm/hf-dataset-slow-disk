"""Wiring between isolated Parquet preparation and batch preparation stages."""

from __future__ import annotations

import multiprocessing
import queue
import time
from typing import Any, Iterator

from .batch_preparer import fill_batch_buffer, fill_mixed_batch_buffer
from .dataset import Dataset
from .parquet_preparer import ParquetPreparer


# Keep at most four final mixed batches in flight.  This deliberately remains
# an internal constant until the demand-driven runtime has proven stable in
# production.
MIX_PREFETCH_BATCHES = 4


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
        # Every decoded payload must be bounded, including the next required
        # sequence.  Otherwise that worker can decode an entire Parquet shard
        # into an unbounded transport queue while the consumer trains on the
        # first batch.  ``_receive()`` drains any out-of-order payloads when a
        # consumer asks for data, so a full queue cannot deadlock progress.
        self._results = self._context.Queue(maxsize=buffer_size)
        self._workers: list[Any] = []
        self._finished_workers = 0
        self._closed = False
        self._parquet: ParquetPreparer | None = None
        self._pending = {column: [] for column in dataset.column_names}
        self._sample_mixing = bool(getattr(dataset, "_sample_mixing", False))
        self._fragments: dict[
            int, dict[int, tuple[dict[str, list[Any]], bool, int | None]]
        ] = {}
        self._fragment_counts: dict[int, int] = {}
        self._next_sequence = 0
        self._next_fragment = 0
        self._expected_sequence = self._context.Value("q", 0)
        self._reorder_slots = self._context.BoundedSemaphore(buffer_size)
        self._mixed_plan_queue: Any | None = None
        self._mixed_results: dict[int, dict[str, list[Any]]] = {}
        self._mixed_next_sequence = 0
        self._mixed_next_to_emit = 0
        if self._sample_mixing:
            from .concat_dataset import _FenwickTree

            self._selector_tree = _FenwickTree(dataset._concat_selector_remaining)
            self._selector_position = dataset._concat_selector_position
            self._mixed_cursors = dataset._mixed_source_cursors()
            self._mixed_plan_queue = self._context.Queue(maxsize=MIX_PREFETCH_BATCHES)
            dataset._clear_sync_cache()
            for worker_index in range(num_workers):
                worker = self._context.Process(
                    target=fill_mixed_batch_buffer,
                    args=(dataset, self._mixed_plan_queue, self._results),
                    name=f"slow-dataset-mixed-{worker_index}",
                    daemon=True,
                )
                worker.start()
                self._workers.append(worker)
            return

        dataset._clear_sync_cache()
        for worker_index in range(num_workers):
            worker = self._context.Process(
                target=fill_batch_buffer,
                args=(
                    dataset,
                    self._prepared,
                    self._results,
                    batch_size,
                    self._reorder_slots,
                    self._expected_sequence,
                ),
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
        if self._sample_mixing:
            return self._get_mixed(timeout)
        deadline = None if timeout is None else time.monotonic() + timeout
        while len(self._pending[self.dataset.column_names[0]]) < self.batch_size:
            if self._promote_next_fragment():
                continue
            if self._finished_workers == self.num_workers:
                break
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            self._receive(remaining)

        pending_rows = len(self._pending[self.dataset.column_names[0]])
        if pending_rows == 0:
            self.close()
            raise StopIteration
        rows = min(self.batch_size, pending_rows)
        batch = {column: values[:rows] for column, values in self._pending.items()}
        for column in self._pending:
            del self._pending[column][:rows]
        return batch

    def _get_mixed(self, timeout: float | None) -> dict[str, list[Any]]:
        """Return one demand-decoded deterministic mixed batch."""
        from .concat_dataset import _stable_uint

        deadline = None if timeout is None else time.monotonic() + timeout
        self._schedule_mixed_batches(_stable_uint)
        if self._mixed_next_to_emit == self._mixed_next_sequence:
            self.close()
            raise StopIteration
        while self._mixed_next_to_emit not in self._mixed_results:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            self._receive_mixed(remaining)
        batch = self._mixed_results.pop(self._mixed_next_to_emit)
        self._mixed_next_to_emit += 1
        return batch

    def _schedule_mixed_batches(self, stable_uint: Any) -> None:
        from .concat_dataset import MixedRowLocator

        assert self._mixed_plan_queue is not None
        while (
            self._mixed_next_sequence - self._mixed_next_to_emit < MIX_PREFETCH_BATCHES
            and self._selector_tree.total
        ):
            locators = []
            rows = min(self.batch_size, self._selector_tree.total)
            for _ in range(rows):
                draw = (
                    stable_uint(
                        self.dataset.seed,
                        self.dataset.epoch,
                        "sample-source",
                        self._selector_position,
                    )
                    % self._selector_tree.total
                )
                source_index = self._selector_tree.find_by_offset(draw)
                chunk_position, row_index = self._mixed_cursors[source_index]
                chunk_index = self.dataset._source_chunk_orders[source_index][chunk_position]
                locators.append(MixedRowLocator(chunk_index, row_index))
                self._selector_tree.add(source_index, -1)
                self._selector_position += 1
                if row_index + 1 == self.dataset.chunks[chunk_index].rows:
                    self._mixed_cursors[source_index] = (chunk_position + 1, 0)
                else:
                    self._mixed_cursors[source_index] = (chunk_position, row_index + 1)
            self._mixed_plan_queue.put((self._mixed_next_sequence, tuple(locators)))
            self._mixed_next_sequence += 1

    def _receive_mixed(self, timeout: float | None) -> None:
        try:
            kind, payload = self._results.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("Timed out waiting for a mixed batch") from None
        if kind == "mixed_batch":
            sequence, batch = payload
            self._mixed_results[sequence] = batch
        elif kind == "error":
            self.close()
            raise RuntimeError(f"Background dataset stage failed:\n{payload}")

    def _receive(self, timeout: float | None) -> None:
        while self._finished_workers < self.num_workers:
            try:
                kind, payload = self._results.get(timeout=timeout)
            except queue.Empty:
                raise TimeoutError("Timed out waiting for a prepared batch") from None
            if kind == "fragment":
                sequence, fragment, batch, uses_reorder_slot, source_index = payload
                self._fragments.setdefault(sequence, {})[fragment] = (
                    batch,
                    uses_reorder_slot,
                    source_index,
                )
                return
            if kind == "chunk_done":
                sequence, fragments = payload
                self._fragment_counts[sequence] = fragments
                return
            if kind == "error":
                self.close()
                raise RuntimeError(f"Background dataset stage failed:\n{payload}")
            self._finished_workers += 1

    def _promote_next_fragment(self) -> bool:
        fragments = self._fragments.get(self._next_sequence, {})
        stored = fragments.get(self._next_fragment)
        if stored is not None:
            batch, uses_reorder_slot, source_index = stored
            destination = self._pending
            for column in destination:
                destination[column].extend(batch[column])
            del fragments[self._next_fragment]
            self._next_fragment += 1
            if uses_reorder_slot:
                self._reorder_slots.release()
            self._advance_completed_chunk()
            return True
        return self._advance_completed_chunk()

    def _advance_completed_chunk(self) -> bool:
        fragment_count = self._fragment_counts.get(self._next_sequence)
        if fragment_count is None or self._next_fragment != fragment_count:
            return False
        self._fragment_counts.pop(self._next_sequence)
        self._fragments.pop(self._next_sequence, None)
        self._next_sequence += 1
        self._next_fragment = 0
        with self._expected_sequence.get_lock():
            self._expected_sequence.value = self._next_sequence
        return True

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
        if self._parquet is not None:
            self._parquet.close()
        for worker in self._workers:
            if worker.is_alive():
                worker.terminate()
            worker.join()
        self._prepared.close()
        self._results.close()
        if self._mixed_plan_queue is not None:
            self._mixed_plan_queue.close()

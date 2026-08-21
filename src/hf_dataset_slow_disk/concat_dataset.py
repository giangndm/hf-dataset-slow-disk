"""Deterministic concatenation with one shared slow-disk runtime pipeline."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .dataset import CollateFn, Dataset, ParquetChunk, _decode_audio

TransformFn = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class DatasetSource:
    """Immutable I/O metadata captured from one input dataset occurrence."""

    chunks: tuple[ParquetChunk, ...]
    remote: bool
    repo_id: str | None
    revision: str | None
    token: str | bool | None
    block_size: int
    transform_fn: TransformFn | None = None

    def artifact_key(self, chunk_index: int) -> tuple[Any, ...]:
        """Identify one physical artifact independently of source occurrence."""
        chunk = self.chunks[chunk_index]
        return (self.remote, self.repo_id, self.revision, chunk.path)

    def prepare(self, chunk_index: int) -> str:
        """Resolve a source chunk through local storage or the Hub cache."""
        chunk = self.chunks[chunk_index]
        if not self.remote:
            return chunk.path
        from huggingface_hub import hf_hub_download

        assert self.repo_id is not None and self.revision is not None
        return hf_hub_download(
            repo_id=self.repo_id,
            filename=chunk.path,
            repo_type="dataset",
            revision=self.revision,
            token=self.token,
            library_name="hf-dataset-slow-disk",
        )


@dataclass(frozen=True)
class MixedRowLocator:
    """One row selected for a mixed batch before audio is decoded."""

    chunk_index: int
    row_index: int


class _FenwickTree:
    """Mutable prefix-sum tree used for row-weighted source selection."""

    def __init__(self, values: Sequence[int]) -> None:
        self._size = len(values)
        self._tree = [0] * (self._size + 1)
        for index, value in enumerate(values):
            self.add(index, value)

    def add(self, index: int, delta: int) -> None:
        """Add ``delta`` to one zero-based source weight."""
        cursor = index + 1
        while cursor <= self._size:
            self._tree[cursor] += delta
            cursor += cursor & -cursor

    @property
    def total(self) -> int:
        """Return the sum of all remaining source weights."""
        cursor = self._size
        result = 0
        while cursor:
            result += self._tree[cursor]
            cursor -= cursor & -cursor
        return result

    def find_by_offset(self, offset: int) -> int:
        """Find the first source whose exclusive prefix exceeds ``offset``."""
        index = 0
        bit = 1 << (self._size.bit_length() - 1)
        while bit:
            candidate = index + bit
            if candidate <= self._size and self._tree[candidate] <= offset:
                offset -= self._tree[candidate]
                index = candidate
            bit >>= 1
        return index


def _stable_uint(seed: int, epoch: int, domain: str, counter: int) -> int:
    """Generate a platform-independent unsigned integer from stable inputs."""
    payload = json.dumps(
        [seed, epoch, domain, counter], separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest(), "big")


def _stable_shuffle(values: list[int], seed: int, epoch: int, domain: str) -> None:
    """Shuffle in place with hash-driven Fisher-Yates, independent of Python RNG."""
    counter = 0
    for end in range(len(values) - 1, 0, -1):
        selected = _stable_uint(seed, epoch, domain, counter) % (end + 1)
        values[end], values[selected] = values[selected], values[end]
        counter += 1


class ConcatDataset(Dataset):
    """Concatenate datasets using deterministic weighted sample selection.

    Input datasets are treated as immutable metadata sources. This object owns
    one downloader, one worker pool, and one decoded batch buffer; it neither
    consumes from nor closes the input datasets' existing pipelines.
    """

    def __init__(
        self,
        datasets: Sequence[Dataset],
        *,
        batch_size: int | None = None,
        num_workers: int | None = None,
        buffer_size: int | None = None,
        parquet_buffer_size: int | None = None,
        transform_fns: Sequence[TransformFn | None] | None = None,
        column_names: Sequence[str] | None = None,
        collate_fn: CollateFn | None = None,
    ) -> None:
        flattened = _flatten_datasets(datasets)
        if not flattened:
            raise ValueError("concatenate_datasets() requires at least one dataset")
        first = flattened[0]
        if transform_fns is None:
            flattened_transforms: list[TransformFn | None] = [None] * len(flattened)
        else:
            flattened_transforms = list(transform_fns)
            if len(flattened_transforms) != len(flattened):
                raise ValueError("transform_fns must contain one entry per flattened dataset source")
        output_columns = list(first.column_names) if column_names is None else list(column_names)
        if not output_columns:
            raise ValueError("column_names must contain at least one output column")
        _validate_compatible(flattened, flattened_transforms, column_names)

        self._source_specs = tuple(
            _snapshot_source(dataset, transform_fn)
            for dataset, transform_fn in zip(flattened, flattened_transforms, strict=True)
        )
        composite_chunks: list[ParquetChunk] = []
        self._chunk_sources: list[tuple[int, int]] = []
        for source_index, source in enumerate(self._source_specs):
            for source_chunk_index, chunk in enumerate(source.chunks):
                composite_chunks.append(chunk)
                self._chunk_sources.append((source_index, source_chunk_index))

        self.source_fingerprints = tuple(_source_fingerprint(source) for source in self._source_specs)
        self.fingerprint = _concat_fingerprint(self.source_fingerprints)
        self.shuffle_strategy = "weighted_samples"
        self.sample_mixing = True
        self._sample_mixing = False
        self._source_row_counts = tuple(
            sum(chunk.rows for chunk in source.chunks) for source in self._source_specs
        )
        super().__init__(
            composite_chunks,
            remote=False,
            column_names=output_columns,
            audio_column=first.audio_column,
            decode_audio=first.decode_audio,
            sampling_rate=first.sampling_rate,
            shuffle_chunks=False,
            shuffle_within_chunk=False,
            seed=42,
            batch_size=first.batch_size if batch_size is None else batch_size,
            num_workers=first.num_workers if num_workers is None else num_workers,
            buffer_size=first.buffer_size if buffer_size is None else buffer_size,
            parquet_buffer_size=(
                first.parquet_buffer_size
                if parquet_buffer_size is None
                else parquet_buffer_size
            ),
            collate_fn=collate_fn,
            revision=self.fingerprint,
        )

    def shuffle(
        self, seed: int | None = None, *, sample_mixing: bool = True, **kwargs: Any
    ) -> ConcatDataset:
        """Shuffle chunks, optionally avoiding unbounded cross-source pending rows."""
        self.sample_mixing = sample_mixing
        return super().shuffle(seed=seed, **kwargs)

    def set_epoch(self, epoch: int) -> None:
        """Build source cursors and reset deterministic sample mixing for an epoch."""
        self.epoch = epoch
        self._skip_batches = 0
        self.batch_idx = 0
        self._concat_consumed_rows = tuple(0 for _ in self._source_specs)
        self._concat_selector_remaining = self._source_row_counts
        self._concat_selector_position = 0

        # Concatenation itself preserves source and chunk order. Randomized
        # chunk preparation and sample mixing are enabled only by ``shuffle()``.
        if not self.shuffle_chunks:
            self._sample_mixing = False
            order = list(range(len(self.chunks)))
            self._chunk_order = order
            self._chunk_offsets = [0]
            for chunk_index in order:
                self._chunk_offsets.append(self._chunk_offsets[-1] + self.chunks[chunk_index].rows)
            self._restart_prefetch()
            return

        self._sample_mixing = self.sample_mixing
        if not self._sample_mixing:
            order = list(range(len(self.chunks)))
            _stable_shuffle(order, self.seed, epoch, "chunks")
            self._chunk_order = order
            self._chunk_offsets = [0]
            for chunk_index in order:
                self._chunk_offsets.append(self._chunk_offsets[-1] + self.chunks[chunk_index].rows)
            self._restart_prefetch()
            return

        per_source: list[list[int]] = []
        global_index = 0
        for source_index, source in enumerate(self._source_specs):
            indices = list(range(global_index, global_index + len(source.chunks)))
            _stable_shuffle(indices, self.seed, epoch, f"source:{source_index}")
            per_source.append(indices)
            global_index += len(source.chunks)

        positions = [0] * len(per_source)
        remaining = [sum(chunk.rows for chunk in source.chunks) for source in self._source_specs]
        weights = _FenwickTree(remaining)
        order: list[int] = []
        decision = 0
        while weights.total:
            offset = _stable_uint(self.seed, epoch, "weighted-source", decision) % weights.total
            source_index = weights.find_by_offset(offset)
            chunk_index = per_source[source_index][positions[source_index]]
            positions[source_index] += 1
            order.append(chunk_index)
            rows = self.chunks[chunk_index].rows
            remaining[source_index] -= rows
            weights.add(source_index, -rows)
            decision += 1

        self._chunk_order = order
        self._source_chunk_orders = tuple(tuple(indices) for indices in per_source)
        self._chunk_offsets = [0]
        for chunk_index in order:
            self._chunk_offsets.append(self._chunk_offsets[-1] + self.chunks[chunk_index].rows)
        self._restart_prefetch()

    def _mixed_source_cursors(self) -> list[tuple[int, int]]:
        """Return per-source (chunk-position, row-position) resume cursors."""
        cursors: list[tuple[int, int]] = []
        for source_index, consumed in enumerate(self._concat_consumed_rows):
            remaining = consumed
            chunk_position = 0
            for chunk_index in self._source_chunk_orders[source_index]:
                rows = self.chunks[chunk_index].rows
                if remaining < rows:
                    cursors.append((chunk_position, remaining))
                    break
                remaining -= rows
                chunk_position += 1
            else:
                cursors.append((chunk_position, 0))
        return cursors

    def set_batch_idx(self, batch_idx: int) -> ConcatDataset:
        """Seek to a deterministic mixed-batch position without performing I/O."""
        batch_count = math.ceil(len(self) / self.batch_size)
        if not 0 <= batch_idx <= batch_count:
            raise ValueError(f"batch_idx must be between 0 and {batch_count}, got {batch_idx}")
        sample_offset = min(batch_idx * self.batch_size, len(self))
        consumed, remaining = self._selector_state_at(sample_offset)
        self.batch_idx = batch_idx
        self._skip_batches = 0
        self._concat_consumed_rows = tuple(consumed)
        self._concat_selector_remaining = tuple(remaining)
        self._concat_selector_position = sample_offset
        self._restart_prefetch()
        return self

    def _selector_state_at(self, sample_offset: int) -> tuple[list[int], list[int]]:
        """Replay source labels only; this never opens or decodes a Parquet file."""
        remaining = list(self._source_row_counts)
        consumed = [0] * len(remaining)
        weights = _FenwickTree(remaining)
        for position in range(sample_offset):
            draw = _stable_uint(self.seed, self.epoch, "sample-source", position) % weights.total
            source_index = weights.find_by_offset(draw)
            weights.add(source_index, -1)
            remaining[source_index] -= 1
            consumed[source_index] += 1
        return consumed, remaining

    def _source_for_chunk(self, chunk_index: int) -> int:
        """Return the logical source occurrence owning a composite chunk."""
        return self._chunk_sources[chunk_index][0]

    def _prepare_chunk(self, chunk_index: int) -> str:
        source_index, source_chunk_index = self._chunk_sources[chunk_index]
        return self._source_specs[source_index].prepare(source_chunk_index)

    def _chunk_artifact_key(self, chunk_index: int) -> tuple[Any, ...]:
        source_index, source_chunk_index = self._chunk_sources[chunk_index]
        return self._source_specs[source_index].artifact_key(source_chunk_index)

    def _read_chunk(
        self,
        chunk_index: int,
        columns: Sequence[str] | None = None,
        local_path: str | None = None,
        row_skip: int = 0,
    ) -> list[dict[str, Any]]:
        """Read a composite chunk while preserving its source coordinates."""
        import pyarrow.parquet as pq

        source_index, source_chunk_index = self._chunk_sources[chunk_index]
        source = self._source_specs[source_index]
        chunk = source.chunks[source_chunk_index]
        path = local_path if local_path is not None else source.prepare(source_chunk_index)
        with open(path, "rb") as stream:
            table = pq.ParquetFile(stream).read_row_group(chunk.row_group, columns=columns)
        rows = table.slice(chunk.row_start, chunk.rows).to_pylist()
        if len(rows) != chunk.rows:
            raise RuntimeError(f"Parquet chunk size changed: {chunk.path}, row group {chunk.row_group}")
        if self.shuffle_within_chunk:
            _stable_shuffle(rows, self.seed, self.epoch, f"rows:{source_index}:{source_chunk_index}")
        rows = rows[row_skip:]
        if self.decode_audio and self.audio_column and self.audio_column in table.column_names:
            for row in rows:
                row[self.audio_column] = _decode_audio(row[self.audio_column], self.sampling_rate)
        if source.transform_fn is not None:
            rows = [source.transform_fn(row) for row in rows]
        expected_columns = set(self.column_names)
        for row in rows:
            if set(row) != expected_columns:
                raise ValueError(
                    "transform_fn must return exactly the configured columns; "
                    f"expected {self.column_names!r}, got {list(row)!r}"
                )
        return rows

    def _read_mixed_rows(self, locators: Sequence[MixedRowLocator]) -> dict[str, list[Any]]:
        """Read and decode only rows selected for one final mixed batch.

        A Parquet row group remains the physical read unit, but only selected
        rows become Python objects or decoded waveforms.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        grouped: dict[int, list[tuple[int, int]]] = {}
        for output_index, locator in enumerate(locators):
            grouped.setdefault(locator.chunk_index, []).append((output_index, locator.row_index))
        output: list[dict[str, Any] | None] = [None] * len(locators)
        expected_columns = set(self.column_names)
        for chunk_index, selections in grouped.items():
            source_index, source_chunk_index = self._chunk_sources[chunk_index]
            source = self._source_specs[source_index]
            chunk = source.chunks[source_chunk_index]
            with open(source.prepare(source_chunk_index), "rb") as stream:
                table = pq.ParquetFile(stream).read_row_group(chunk.row_group)
            logical_indices = [row_index for _, row_index in selections]
            if any(not 0 <= row_index < chunk.rows for row_index in logical_indices):
                raise RuntimeError(f"Invalid mixed row locator for {chunk.path}")
            if self.shuffle_within_chunk:
                order = list(range(chunk.rows))
                _stable_shuffle(order, self.seed, self.epoch, f"rows:{source_index}:{source_chunk_index}")
                physical_indices = [chunk.row_start + order[row_index] for row_index in logical_indices]
            else:
                physical_indices = [chunk.row_start + row_index for row_index in logical_indices]
            rows = table.take(pa.array(physical_indices)).to_pylist()
            for (output_index, _), row in zip(selections, rows, strict=True):
                if self.decode_audio and self.audio_column and self.audio_column in table.column_names:
                    try:
                        row[self.audio_column] = _decode_audio(row[self.audio_column], self.sampling_rate)
                    except (OSError, RuntimeError, ValueError) as error:
                        raise ValueError(f"Cannot decode audio in {chunk.path}: {error}") from error
                if source.transform_fn is not None:
                    row = source.transform_fn(row)
                if set(row) != expected_columns:
                    raise ValueError(
                        "transform_fn must return exactly the configured columns; "
                        f"expected {self.column_names!r}, got {list(row)!r}"
                    )
                output[output_index] = row
        if any(row is None for row in output):
            raise RuntimeError("Mixed batch did not materialize every planned row")
        return {column: [row[column] for row in output] for column in self.column_names}  # type: ignore[index]


def concatenate_datasets(
    datasets: Sequence[Dataset],
    *,
    batch_size: int | None = None,
    num_workers: int | None = None,
    buffer_size: int | None = None,
    parquet_buffer_size: int | None = None,
    transform_fns: Sequence[TransformFn | None] | None = None,
    column_names: Sequence[str] | None = None,
    collate_fn: CollateFn | None = None,
) -> ConcatDataset:
    """Create one deterministic slow-disk dataset from multiple datasets.

    Performance configuration defaults to the first dataset and may be
    overridden here. Use one top-level, process-pickleable ``transform_fn`` per
    source to normalize incompatible schemas inside background workers.
    """
    return ConcatDataset(
        datasets,
        batch_size=batch_size,
        num_workers=num_workers,
        buffer_size=buffer_size,
        parquet_buffer_size=parquet_buffer_size,
        transform_fns=transform_fns,
        column_names=column_names,
        collate_fn=collate_fn,
    )


def _flatten_datasets(datasets: Sequence[Dataset]) -> list[Dataset]:
    flattened: list[Dataset] = []
    for dataset in datasets:
        if isinstance(dataset, ConcatDataset):
            flattened.extend(_datasets_from_specs(dataset))
        else:
            flattened.append(dataset)
    return flattened


def _datasets_from_specs(dataset: ConcatDataset) -> list[Dataset]:
    """Create detached metadata-only Dataset objects for nested flattening."""
    detached: list[Dataset] = []
    for source in dataset._source_specs:
        item = Dataset.__new__(Dataset)
        item.chunks = list(source.chunks)
        item.column_names = list(dataset.column_names)
        item.features = dict(dataset.features)
        item.audio_column = dataset.audio_column
        item.decode_audio = dataset.decode_audio
        item.sampling_rate = dataset.sampling_rate
        item.shuffle_chunks = dataset.shuffle_chunks
        item.repeat = 1
        item.shuffle_within_chunk = dataset.shuffle_within_chunk
        item.seed = dataset.seed
        item.batch_size = dataset.batch_size
        item.num_workers = dataset.num_workers
        item.buffer_size = dataset.buffer_size
        item.parquet_buffer_size = dataset.parquet_buffer_size
        item._remote = source.remote
        item._repo_id = source.repo_id
        item._revision = source.revision
        item._token = source.token
        item._block_size = source.block_size
        item._concat_transform_fn = source.transform_fn
        detached.append(item)
    return detached


def _snapshot_source(dataset: Dataset, transform_fn: TransformFn | None = None) -> DatasetSource:
    return DatasetSource(
        chunks=tuple(dataset.chunks),
        remote=dataset._remote,
        repo_id=dataset._repo_id,
        revision=dataset._revision,
        token=dataset._token,
        block_size=dataset._block_size,
        transform_fn=(
            transform_fn
            if transform_fn is not None
            else getattr(dataset, "_concat_transform_fn", None)
        ),
    )


def _validate_compatible(
    datasets: Sequence[Dataset],
    transform_fns: Sequence[TransformFn | None],
    output_columns: Sequence[str] | None,
) -> None:
    first = datasets[0]
    expected_audio = (first.audio_column, first.decode_audio, first.sampling_rate)
    for index, dataset in enumerate(datasets[1:], start=1):
        actual_audio = (dataset.audio_column, dataset.decode_audio, dataset.sampling_rate)
        if actual_audio != expected_audio:
            raise ValueError(f"Dataset at index {index} has an incompatible audio configuration")
    uses_transforms = any(transform_fn is not None for transform_fn in transform_fns)
    if uses_transforms and output_columns is None:
        raise ValueError("column_names is required when transform_fns are used")
    if not uses_transforms:
        expected_columns = tuple(first.column_names)
        for index, dataset in enumerate(datasets[1:], start=1):
            if tuple(dataset.column_names) != expected_columns:
                raise ValueError(f"Dataset at index {index} has incompatible columns")


def _source_fingerprint(source: DatasetSource) -> str:
    payload = {
        "remote": source.remote,
        "repo_id": source.repo_id,
        "revision": source.revision,
        "chunks": [chunk.__dict__ for chunk in source.chunks],
        "transform": (
            None
            if source.transform_fn is None
            else f"{source.transform_fn.__module__}.{source.transform_fn.__qualname__}"
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _concat_fingerprint(source_fingerprints: Sequence[str]) -> str:
    payload = {"version": 2, "sources": list(source_fingerprints), "strategy": "weighted_samples"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

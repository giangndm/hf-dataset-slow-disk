"""Lazy Parquet dataset with one-chunk RAM cache and locality-aware shuffle."""

from __future__ import annotations

import bisect
import hashlib
import io
import json
import logging
import math
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from .prefetch_pipeline import PrefetchLoader

FileList = str | Path | Sequence[str | Path]
DataFiles = FileList | Mapping[str, FileList] | None
CollateFn = Callable[[dict[str, list[Any]]], dict[str, list[Any]]]
_LOGGER = logging.getLogger("hf_dataset_slow_disk")
_MANIFEST_FORMAT_VERSION = 3


@dataclass(frozen=True)
class Audio:
    """Configure lazy audio decoding for an audio column.

    Args:
        sampling_rate: Required source sampling rate. If provided, decoding
            raises ``ValueError`` when a file uses a different rate. The library
            does not resample implicitly. Leave this as ``None`` to preserve the
            source rate.
        decode: Decode audio to a mono ``float32`` NumPy array when a worker
            loads its chunk. Set this to ``False`` to return the raw Parquet
            representation.

    Example:
        ``dataset.cast_column("audio", Audio(sampling_rate=16_000))``
    """

    sampling_rate: int | None = None
    decode: bool = True


@dataclass(frozen=True)
class ParquetChunk:
    """Describe one contiguous row range inside a Parquet row group.

    Attributes:
        path: Local path or Hugging Face filesystem path.
        row_group: Zero-based Parquet row-group index.
        row_start: First exposed row inside the row group.
        rows: Number of exposed rows.

    Users normally receive these objects through ``Dataset.chunks`` rather
    than constructing them directly.
    """

    path: str
    row_group: int
    row_start: int
    rows: int


def _decode_audio(value: Any, target_rate: int | None) -> dict[str, Any]:
    import soundfile as sf

    source = value
    if isinstance(value, Mapping):
        if value.get("bytes") is not None:
            source = io.BytesIO(value["bytes"])
        elif value.get("path") is not None:
            source = value["path"]
    elif isinstance(value, (bytes, bytearray, memoryview)):
        source = io.BytesIO(bytes(value))

    array, sampling_rate = sf.read(source, dtype="float32", always_2d=False)
    if array.ndim == 2:
        array = array.mean(axis=1)
    if target_rate is not None and sampling_rate != target_rate:
        raise ValueError(
            f"Audio has sampling rate {sampling_rate}, expected {target_rate}; "
            "resampling is intentionally not implicit"
        )
    return {"array": np.asarray(array, dtype=np.float32), "sampling_rate": sampling_rate}


class Dataset:
    """Map-style Parquet dataset optimized for sequential chunk access.

    The dataset reads one Parquet row group at a time and caches only the most
    recently accessed chunk during synchronous access. Prefer
    :meth:`from_parquet`, :meth:`from_hub`, or :func:`load_dataset` over calling
    this low-level constructor directly.

    Args:
        chunks: Ordered Parquet row ranges exposed by this dataset.
        remote: Whether paths must be opened through ``HfFileSystem``.
        column_names: Columns available in every row.
        audio_column: Column decoded by :meth:`cast_column`. Set to ``None`` to
            disable special audio handling.
        decode_audio: Decode audio when a chunk is materialized.
        sampling_rate: Optional required audio sampling rate.
        repeat: Number of times to expose every chunk per epoch.
        shuffle_chunks: Shuffle row-group order for each epoch.
        shuffle_within_chunk: Shuffle rows independently inside each chunk.
        seed: Base seed used for deterministic shuffling.
        token: Hugging Face token, ``True`` for the saved token, or ``None`` for
            unauthenticated access.
        block_size: Range-read block size in bytes for remote Parquet files.
        batch_size: Samples returned by each integrated ``get()`` call.
        num_workers: Background processes that fill the decoded batch buffer.
        buffer_size: Maximum prefetched batches held in memory.
        parquet_buffer_size: Maximum downloaded-ahead Parquet files waiting for
            batch workers. The default keeps the current and next shard ready.

    Raises:
        ValueError: If ``chunks`` is empty.
    """

    def __init__(
        self,
        chunks: Sequence[ParquetChunk],
        *,
        remote: bool,
        column_names: Sequence[str],
        audio_column: str | None = "audio",
        decode_audio: bool = True,
        sampling_rate: int | None = None,
        repeat: int = 1,
        shuffle_chunks: bool = False,
        shuffle_within_chunk: bool = False,
        seed: int = 42,
        token: str | bool | None = None,
        block_size: int = 5 * 1024 * 1024,
        batch_size: int = 8,
        num_workers: int = 1,
        buffer_size: int = 8,
        parquet_buffer_size: int = 2,
        collate_fn: CollateFn | None = None,
        repo_id: str | None = None,
        revision: str | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("Parquet sources contain no rows")
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat <= 0:
            raise ValueError("repeat must be a positive integer")
        if min(batch_size, num_workers, buffer_size, parquet_buffer_size) <= 0:
            raise ValueError("batch_size, num_workers, buffer_size, and parquet_buffer_size must be positive")
        # Repeat logical chunk occurrences before the epoch schedule is built.
        # This keeps storage metadata immutable and reuses the same Parquet files.
        self.repeat = repeat
        self.chunks = list(chunks) * repeat
        self.column_names = list(column_names)
        self.features = {name: None for name in self.column_names}
        self.audio_column = audio_column
        self.decode_audio = decode_audio
        self.sampling_rate = sampling_rate
        self.shuffle_chunks = shuffle_chunks
        self.shuffle_within_chunk = shuffle_within_chunk
        self.seed = seed
        self.epoch = 0
        self._remote = remote
        self._token = token
        self._block_size = block_size
        self._repo_id = repo_id
        self._revision = revision
        self.repo_id = repo_id
        self.revision = revision
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.buffer_size = buffer_size
        self.parquet_buffer_size = parquet_buffer_size
        self.collate_fn = collate_fn
        self._pid = os.getpid()
        self._filesystem: Any | None = None
        self._cached_chunk_index = -1
        self._cached_rows: list[dict[str, Any]] = []
        self._prefetch_loader: PrefetchLoader | None = None
        self._prefetch_enabled = False
        self._skip_batches = 0
        self.batch_idx = 0
        self.set_epoch(0)
        self._prefetch_enabled = True

    @classmethod
    def from_parquet(
        cls,
        paths: FileList,
        *,
        audio_column: str | None = "audio",
        decode_audio: bool = True,
        sampling_rate: int | None = None,
        repeat: int = 1,
        max_samples: int | None = None,
        batch_size: int = 8,
        num_workers: int = 1,
        buffer_size: int = 8,
        parquet_buffer_size: int = 2,
        collate_fn: CollateFn | None = None,
    ) -> Dataset:
        """Create a lazy dataset from one or more local Parquet files.

        Args:
            paths: A path or ordered sequence of paths to existing Parquet files.
            audio_column: Column to decode as audio, or ``None`` to disable it.
            decode_audio: Decode audio while materializing each chunk.
            sampling_rate: Optional required source sampling rate.
            repeat: Number of times to expose every chunk per epoch. Repeated
                chunks are scheduled before shuffling and reuse the same files.
            max_samples: Expose at most this many rows from the file prefix.
            batch_size: Samples returned by integrated batch access.
            num_workers: Background Parquet read and audio decode processes.
            buffer_size: Maximum decoded batches waiting for the consumer.
            parquet_buffer_size: Maximum prepared Parquet files waiting for
                batch workers.

        Returns:
            A map-style ``Dataset`` backed by the supplied files.

        Raises:
            FileNotFoundError: If any supplied path does not exist.
            ValueError: If the Parquet sources contain no rows.
        """
        if isinstance(paths, (str, Path)):
            paths = [paths]
        local_paths = [str(Path(path).expanduser()) for path in paths]
        missing = [path for path in local_paths if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(missing[0])
        chunks, columns = _inspect_parquet(local_paths, remote=False, max_samples=max_samples)
        return cls(
            chunks,
            remote=False,
            column_names=columns,
            audio_column=audio_column,
            decode_audio=decode_audio,
            sampling_rate=sampling_rate,
            repeat=repeat,
            batch_size=batch_size,
            num_workers=num_workers,
            buffer_size=buffer_size,
            parquet_buffer_size=parquet_buffer_size,
            collate_fn=collate_fn,
        )

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        split: str = "train",
        data_files: str | Sequence[str] | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
        max_samples: int | None = None,
        block_size: int = 5 * 1024 * 1024,
        audio_column: str | None = "audio",
        decode_audio: bool = True,
        sampling_rate: int | None = None,
        repeat: int = 1,
        batch_size: int = 8,
        num_workers: int = 1,
        buffer_size: int = 8,
        parquet_buffer_size: int = 2,
        collate_fn: CollateFn | None = None,
    ) -> Dataset:
        """Create a lazy dataset from Parquet files on Hugging Face Hub.

        Args:
            repo_id: Hub dataset identifier, for example ``"capleaf/viVoice"``.
            split: Split used for default Parquet file discovery.
            data_files: Glob pattern or patterns relative to the dataset repo.
                The default searches ``data/{split}*.parquet`` and
                ``{split}*.parquet``.
            revision: Optional branch, tag, or commit revision.
            token: Hugging Face authentication token configuration.
            max_samples: Expose at most this many rows from the dataset prefix.
            block_size: Remote range-read block size in bytes.
            audio_column: Column to decode as audio, or ``None`` to disable it.
            decode_audio: Decode audio while materializing each chunk.
            sampling_rate: Optional required source sampling rate.
            repeat: Number of times to expose every chunk per epoch. Repeated
                chunks are scheduled before shuffling and reuse the Hub cache.
            batch_size: Samples returned by integrated batch access.
            num_workers: Background Parquet read and audio decode processes.
            buffer_size: Maximum decoded batches waiting for the consumer.
            parquet_buffer_size: Maximum downloaded-ahead Parquet files.

        Returns:
            A map-style ``Dataset`` that performs lazy Hub range reads.

        Raises:
            FileNotFoundError: If no matching Parquet files are found.
            ValueError: If the matched files contain no rows.
        """
        from huggingface_hub import HfApi, HfFileSystem

        info = HfApi(token=token).dataset_info(repo_id, revision=revision)
        resolved_revision = info.sha
        if not resolved_revision:
            raise ValueError(f"Hub did not return a commit revision for dataset {repo_id!r}")
        filesystem = HfFileSystem(token=token, block_size=block_size)
        prefix = f"datasets/{repo_id}@{resolved_revision}"
        patterns = _patterns_for_split(split, data_files)
        chunks, columns = _load_or_create_hub_manifest(
            repo_id=repo_id,
            revision=resolved_revision,
            patterns=patterns,
            prefix=prefix,
            max_samples=max_samples,
            filesystem=filesystem,
        )
        return cls(
            chunks,
            remote=True,
            column_names=columns,
            token=token,
            block_size=block_size,
            audio_column=audio_column,
            decode_audio=decode_audio,
            repeat=repeat,
            sampling_rate=sampling_rate,
            batch_size=batch_size,
            num_workers=num_workers,
            buffer_size=buffer_size,
            parquet_buffer_size=parquet_buffer_size,
            collate_fn=collate_fn,
            repo_id=repo_id,
            revision=resolved_revision,
        )

    def _prepare_parquet(self, path: str) -> str:
        """Resolve one shard to a local path using the standard Hub cache."""
        if not self._remote:
            return path
        from huggingface_hub import hf_hub_download

        assert self._repo_id is not None and self._revision is not None
        _LOGGER.warning("Preparing Parquet shard %s/%s (Hub cache or download)", self._repo_id, path)
        local_path = hf_hub_download(
            repo_id=self._repo_id,
            filename=path,
            repo_type="dataset",
            revision=self._revision,
            token=self._token,
            library_name="hf-dataset-slow-disk",
        )
        _LOGGER.warning("Parquet shard ready: %s", local_path)
        return local_path

    def _prepare_chunk(self, chunk_index: int) -> str:
        """Resolve the Parquet artifact containing one logical chunk."""
        return self._prepare_parquet(self.chunks[chunk_index].path)

    def _chunk_artifact_key(self, chunk_index: int) -> tuple[Any, ...]:
        """Return a stable cache identity used for consecutive task grouping."""
        return (self._repo_id, self._revision, self.chunks[chunk_index].path)

    def _open(self, path: str) -> Any:
        return open(self._prepare_parquet(path), "rb")

    def _reset_worker_state(self) -> None:
        if os.getpid() != self._pid:
            self._pid = os.getpid()
            self._filesystem = None
            self._clear_sync_cache()

    def _read_chunk(
        self,
        chunk_index: int,
        columns: Sequence[str] | None = None,
        local_path: str | None = None,
        row_skip: int = 0,
    ) -> list[dict[str, Any]]:
        import pyarrow.parquet as pq

        chunk = self.chunks[chunk_index]
        with open(local_path, "rb") if local_path is not None else self._open(chunk.path) as source:
            table = pq.ParquetFile(source).read_row_group(chunk.row_group, columns=columns)
        rows = table.slice(chunk.row_start, chunk.rows).to_pylist()
        if len(rows) != chunk.rows:
            raise RuntimeError(f"Parquet chunk size changed: {chunk.path}, row group {chunk.row_group}")
        if self.shuffle_within_chunk:
            random.Random(self.seed + self.epoch * len(self.chunks) + chunk_index).shuffle(rows)
        rows = rows[row_skip:]
        if self.decode_audio and self.audio_column and self.audio_column in table.column_names:
            for row in rows:
                try:
                    row[self.audio_column] = _decode_audio(row[self.audio_column], self.sampling_rate)
                except (OSError, RuntimeError, ValueError) as error:
                    raise ValueError(f"Cannot decode audio in {chunk.path}: {error}") from error
        return rows

    def _rows_for(self, chunk_index: int) -> list[dict[str, Any]]:
        self._reset_worker_state()
        if self._cached_chunk_index != chunk_index:
            self._cached_rows = self._read_chunk(chunk_index)
            self._cached_chunk_index = chunk_index
        return self._cached_rows

    def set_epoch(self, epoch: int) -> None:
        """Select the deterministic chunk schedule for a training epoch.

        Args:
            epoch: Zero-based epoch number. The effective chunk shuffle seed is
                ``seed + epoch``.

        Notes:
            Calling this automatically restarts the integrated workers with the
            new schedule.
        """
        self.epoch = epoch
        self._skip_batches = 0
        self.batch_idx = 0
        chunks_by_path: dict[str, list[int]] = {}
        path_order: list[str] = []
        for chunk_index, chunk in enumerate(self.chunks):
            if chunk.path not in chunks_by_path:
                path_order.append(chunk.path)
                chunks_by_path[chunk.path] = []
            chunks_by_path[chunk.path].append(chunk_index)
        if self.shuffle_chunks:
            random.Random(self.seed + epoch).shuffle(path_order)
        order = [chunk_index for path in path_order for chunk_index in chunks_by_path[path]]
        self._chunk_order = order
        self._chunk_offsets = [0]
        for chunk_index in order:
            self._chunk_offsets.append(self._chunk_offsets[-1] + self.chunks[chunk_index].rows)
        self._restart_prefetch()

    def skip_batches(self, batches: int) -> Dataset:
        """Restart the current epoch after deterministically skipping batches.

        Args:
            batches: Number of complete ``batch_size`` batches already consumed
                in the current epoch.

        Returns:
            This dataset instance, ready to produce the first unconsumed batch.

        Raises:
            ValueError: If ``batches`` is negative.

        Notes:
            Fully skipped chunks are not downloaded or decoded. For exact
            resume, restore the same dataset revision, seed, epoch, batch size,
            and shuffle configuration before calling this method.
        """
        if batches < 0:
            raise ValueError("batches must be non-negative")
        self._skip_batches = batches
        self.batch_idx = batches
        self._restart_prefetch()
        return self

    def set_batch_idx(self, batch_idx: int) -> Dataset:
        """Set the absolute index of the next batch returned in this epoch.

        Args:
            batch_idx: Zero-based next-batch index. ``0`` restarts the epoch;
                ``ceil(len(dataset) / batch_size)`` represents an exhausted
                epoch, including when the last batch is partial.

        Returns:
            This dataset instance with background prefetch restarted at the
            requested deterministic position.

        Raises:
            ValueError: If the index is outside the current epoch.

        Notes:
            Restore checkpoints by calling :meth:`set_epoch` first and then
            this method. Worker and buffer counts do not affect the position.
        """
        batch_count = math.ceil(len(self) / self.batch_size)
        if not 0 <= batch_idx <= batch_count:
            raise ValueError(f"batch_idx must be between 0 and {batch_count}, got {batch_idx}")
        self._skip_batches = batch_idx
        self.batch_idx = batch_idx
        self._restart_prefetch()
        return self

    def shuffle(self, seed: int | None = None, **_: Any) -> Dataset:
        """Enable locality-preserving deterministic shuffle in place.

        Args:
            seed: New base seed. ``None`` keeps the current seed.
            **_: Ignored compatibility options accepted by Hugging Face-style
                callers.

        Returns:
            This dataset instance. Unlike Hugging Face ``Dataset.shuffle``, this
            method intentionally mutates the schedule without building indices.
        """
        if seed is not None:
            self.seed = seed
        self.shuffle_chunks = True
        self.shuffle_within_chunk = True
        self.set_epoch(0)
        return self

    def cast_column(self, column: str, feature: Any) -> Dataset:
        """Configure lazy decoding for the dataset's audio column.

        Args:
            column: Existing column name. It must match ``audio_column``.
            feature: ``Audio`` or a compatible object exposing ``decode`` and
                optional ``sampling_rate`` attributes.

        Returns:
            This dataset instance with its audio decode configuration updated.

        Raises:
            ValueError: If the column is unknown or is not the configured audio
                column.
        """
        if column not in self.column_names:
            raise ValueError(f"Unknown column: {column}")
        if column != self.audio_column:
            raise ValueError("Only the configured audio column can be cast")
        self.decode_audio = bool(feature.decode)
        self.sampling_rate = getattr(feature, "sampling_rate", None)
        self._restart_prefetch()
        return self

    def __len__(self) -> int:
        return self._chunk_offsets[-1]

    def _row(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        sequence_index = bisect.bisect_right(self._chunk_offsets, index) - 1
        chunk_index = self._chunk_order[sequence_index]
        row_index = index - self._chunk_offsets[sequence_index]
        return self._rows_for(chunk_index)[row_index]

    def __getitem__(self, key: int | slice | Sequence[int] | str) -> Any:
        if isinstance(key, str):
            return [self._row(index)[key] for index in range(len(self))]
        if isinstance(key, int):
            return self._row(key)
        indices = range(*key.indices(len(self))) if isinstance(key, slice) else key
        rows = [self._row(index) for index in indices]
        return {column: [row[column] for row in rows] for column in self.column_names}

    def __getitems__(self, indices: list[int]) -> list[dict[str, Any]]:
        return [self._row(index) for index in indices]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield prefetched batches with natural ``for batch in dataset`` syntax.

        Yields:
            Column-oriented batches containing ``batch_size`` samples, except
            for the final batch of the epoch.

        Notes:
            Iteration starts the lazy background pipeline. Use
            :meth:`iter_rows` when individual row dictionaries are required.
        """
        yield from self.iter_batches()

    def iter_rows(self) -> Iterator[dict[str, Any]]:
        """Yield individual rows synchronously in deterministic dataset order.

        This method uses the one-chunk synchronous cache and does not consume
        the background batch iterator.
        """
        for index in range(len(self)):
            yield self._row(index)

    def iter_chunks(self) -> Iterator[list[dict[str, Any]]]:
        """Yield fully materialized chunks in the active epoch schedule.

        Yields:
            Lists of row dictionaries. Audio values are already decoded when
            audio decoding is enabled.

        Notes:
            The returned list is backed by the one-chunk synchronous cache and
            should not be retained when memory is constrained.
        """
        for chunk_index in self._chunk_order:
            yield self._rows_for(chunk_index)

    def get(self, timeout: float | None = None) -> dict[str, list[Any]]:
        """Get one batch from the integrated background prefetch buffer.

        Args:
            timeout: Maximum total seconds for this call to wait for a complete
                batch. ``None`` waits indefinitely.

        Returns:
            A column-oriented decoded batch containing ``batch_size`` samples,
            except for the final batch of the dataset.

        Raises:
            TimeoutError: If worker output does not arrive within ``timeout``.
            RuntimeError: If a background worker fails.
            StopIteration: When the dataset has no buffered samples remaining.
        """
        if self._prefetch_loader is None:
            self._start_prefetch()
        assert self._prefetch_loader is not None
        batch = self._prefetch_loader.get(timeout=timeout)
        self.batch_idx += 1
        if not getattr(self, "_sample_mixing", False):
            self._skip_batches = self.batch_idx
        return batch

    def iter_batches(self) -> Iterator[dict[str, list[Any]]]:
        """Yield batches from the integrated background prefetch buffer."""
        while True:
            try:
                yield self.get()
            except StopIteration:
                return

    def _start_prefetch(self) -> None:
        from .prefetch_pipeline import PrefetchLoader

        self._prefetch_enabled = True
        self._clear_sync_cache()
        self._filesystem = None
        _LOGGER.warning(
            "Starting dataset workers: workers=%d, batch_buffer=%d, parquet_buffer=%d",
            self.num_workers,
            self.buffer_size,
            self.parquet_buffer_size,
        )
        self._prefetch_loader = PrefetchLoader(
            self,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            buffer_size=self.buffer_size,
            parquet_buffer_size=self.parquet_buffer_size,
        )

    def _restart_prefetch(self) -> None:
        self._clear_sync_cache()
        was_running = self._prefetch_loader is not None
        if self._prefetch_loader is not None:
            self._prefetch_loader.close()
            self._prefetch_loader = None
        if self._prefetch_enabled and was_running:
            self._start_prefetch()

    def _clear_sync_cache(self) -> None:
        self._cached_chunk_index = -1
        self._cached_rows = []

    def close(self) -> None:
        """Stop integrated workers and release all dataset caches."""
        self._prefetch_enabled = False
        if self._prefetch_loader is not None:
            self._prefetch_loader.close()
            self._prefetch_loader = None
        self._clear_sync_cache()


ChunkedDataset = Dataset


class DatasetDict(dict[str, Dataset]):
    """Dictionary of named dataset splits with split-wide transformations."""

    def shuffle(self, seed: int | None = None, **kwargs: Any) -> DatasetDict:
        """Enable the same deterministic shuffle configuration on every split."""
        for dataset in self.values():
            dataset.shuffle(seed=seed, **kwargs)
        return self

    def cast_column(self, column: str, feature: Any) -> DatasetDict:
        """Apply an audio column decode configuration to every split."""
        for dataset in self.values():
            dataset.cast_column(column, feature)
        return self


def load_dataset(
    path: str,
    name: str | None = None,
    *,
    split: str | None = None,
    data_files: DataFiles = None,
    revision: str | None = None,
    token: str | bool | None = None,
    max_samples: int | None = None,
    block_size: int = 5 * 1024 * 1024,
    audio_column: str | None = "audio",
    decode_audio: bool = True,
    sampling_rate: int | None = None,
    repeat: int = 1,
    batch_size: int = 8,
    num_workers: int = 1,
    buffer_size: int = 8,
    parquet_buffer_size: int = 2,
    collate_fn: CollateFn | None = None,
) -> Dataset | DatasetDict:
    """Load local or Hugging Face Hub Parquet data lazily.

    Args:
        path: Hub dataset ID, local Parquet path, or ``"parquet"`` when paths
            are supplied through ``data_files``.
        name: Optional Hugging Face-style configuration name. It is accepted for
            API familiarity but does not change Parquet discovery.
        split: Split to return. If omitted for mapping-style local ``data_files``,
            returns a ``DatasetDict``. If omitted for a Hub dataset, returns a
            ``DatasetDict`` containing the ``train`` split.
        data_files: Parquet path, path sequence, glob pattern, or mapping from
            split names to paths/patterns.
        revision: Optional Hub branch, tag, or commit.
        token: Hub authentication token configuration.
        max_samples: Maximum number of prefix rows exposed by the dataset.
        block_size: Remote range-read block size in bytes. Ignored for local
            files.
        audio_column: Column decoded as audio, or ``None`` to disable audio
            handling.
        decode_audio: Decode audio when workers materialize a chunk.
        sampling_rate: Optional required source audio sampling rate. This does
            not perform resampling.
        repeat: Number of times to expose every chunk per epoch. This is useful
            for intentionally oversampling one source before concatenation.
        batch_size: Samples returned by each integrated ``get()`` call.
        num_workers: Background processes used for Parquet I/O and audio decode.
            The default is one worker.
        buffer_size: Maximum prepared batches in the integrated queue. The
            default is eight batches.
        parquet_buffer_size: Maximum prepared Parquet shards waiting for batch
            workers. The default is two shards.

    Returns:
        A ``Dataset`` when a split is selected, otherwise a ``DatasetDict``.

    Raises:
        FileNotFoundError: If local files or matching Hub Parquet files do not
            exist.
        ValueError: If the selected Parquet sources contain no rows.

    Example:
        ``dataset = load_dataset("capleaf/viVoice", split="train")``
    """
    del name  # Dataset configs do not alter Parquet discovery.
    dataset_options = {
        "max_samples": max_samples,
        "audio_column": audio_column,
        "decode_audio": decode_audio,
        "sampling_rate": sampling_rate,
        "repeat": repeat,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "buffer_size": buffer_size,
        "parquet_buffer_size": parquet_buffer_size,
        "collate_fn": collate_fn,
    }
    local = path == "parquet" or Path(path).expanduser().exists()
    if local:
        files = data_files if path == "parquet" else path
        if isinstance(files, Mapping):
            if split is not None:
                return Dataset.from_parquet(files[split], **dataset_options)
            return DatasetDict(
                {key: Dataset.from_parquet(value, **dataset_options) for key, value in files.items()}
            )
        return Dataset.from_parquet(files, **dataset_options)

    selected_split = split or "train"
    dataset = Dataset.from_hub(
        path,
        split=selected_split,
        data_files=data_files,
        revision=revision,
        token=token,
        block_size=block_size,
        **dataset_options,
    )
    return dataset if split is not None else DatasetDict({selected_split: dataset})


def _patterns_for_split(split: str, data_files: str | Sequence[str] | Mapping[str, Any] | None) -> list[str]:
    if isinstance(data_files, Mapping):
        data_files = data_files[split]
    if data_files is None:
        return [f"data/{split}*.parquet", f"{split}*.parquet"]
    return [data_files] if isinstance(data_files, str) else list(data_files)


def _inspect_parquet(
    paths: Sequence[str],
    *,
    remote: bool,
    max_samples: int | None,
    filesystem: Any | None = None,
    progress_label: str | None = None,
) -> tuple[list[ParquetChunk], list[str]]:
    import pyarrow.parquet as pq

    remaining = max_samples
    chunks: list[ParquetChunk] = []
    columns: list[str] = []
    for file_index, path in enumerate(paths, start=1):
        if progress_label is not None:
            _LOGGER.warning(
                "Building metadata cache for %s: scanning Parquet footer %d/%d (%s)",
                progress_label,
                file_index,
                len(paths),
                path.rsplit("/", 1)[-1],
            )
        source = filesystem.open(path, "rb") if remote else open(path, "rb")
        with source:
            parquet = pq.ParquetFile(source)
            if not columns:
                columns = parquet.schema_arrow.names
            metadata = parquet.metadata
        for row_group in range(metadata.num_row_groups):
            rows = metadata.row_group(row_group).num_rows
            exposed_rows = min(rows, remaining) if remaining is not None else rows
            chunks.append(ParquetChunk(path, row_group, 0, exposed_rows))
            if remaining is not None:
                remaining -= exposed_rows
                if remaining == 0:
                    return chunks, columns
    return chunks, columns


def _manifest_path(repo_id: str) -> Path:
    from huggingface_hub.constants import HF_HOME

    safe_repo_id = repo_id.replace("/", "--")
    return Path(HF_HOME) / "slow_disk_cache" / f"{safe_repo_id}.json"


def _manifest_entry_key(revision: str, patterns: Sequence[str]) -> str:
    value = json.dumps(
        {"revision": revision, "patterns": list(patterns)},
        sort_keys=True,
    )
    return hashlib.sha256(value.encode()).hexdigest()


def _load_or_create_hub_manifest(
    *,
    repo_id: str,
    revision: str,
    patterns: Sequence[str],
    prefix: str,
    max_samples: int | None,
    filesystem: Any,
) -> tuple[list[ParquetChunk], list[str]]:
    """Load cached footer metadata or inspect remote Parquet files once."""
    from filelock import FileLock

    manifest_path = _manifest_path(repo_id)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    entry_key = _manifest_entry_key(revision, patterns)

    with FileLock(f"{manifest_path}.lock"):
        manifest = _read_manifest(manifest_path, repo_id)
        entry = manifest["entries"].get(entry_key)
        if entry is not None and entry["complete"]:
            cached = entry
            physical_chunks = [ParquetChunk(**chunk) for chunk in cached["chunks"]]
            _LOGGER.warning(
                "Using metadata cache for %s@%s: %d files, %d chunks, %d samples",
                repo_id,
                revision[:12],
                len(cached["files"]),
                len(physical_chunks),
                cached["total_rows"],
            )
            return _limit_chunks(physical_chunks, max_samples), list(cached["column_names"])

        if entry is None:
            remote_paths = sorted(
                {path for pattern in patterns for path in filesystem.glob(f"{prefix}/{pattern}")}
            )
            if not remote_paths:
                raise FileNotFoundError(
                    f"No Parquet files match {list(patterns)!r} in dataset {repo_id!r}"
                )
            entry = {
                "revision": revision,
                "patterns": list(patterns),
                "column_names": [],
                "files": [path.removeprefix(f"{prefix}/") for path in remote_paths],
                "scanned_files": [],
                "total_rows": 0,
                "chunks": [],
                "complete": False,
            }
            manifest["entries"][entry_key] = entry
            _write_manifest(manifest_path, manifest)
            _LOGGER.warning(
                "Metadata cache miss for %s@%s; scanning %d Parquet footers",
                repo_id,
                revision[:12],
                len(remote_paths),
            )
        else:
            _LOGGER.warning(
                "Resuming metadata cache for %s@%s: %d/%d files already scanned",
                repo_id,
                revision[:12],
                len(entry["scanned_files"]),
                len(entry["files"]),
            )

        scanned_files = set(entry["scanned_files"])
        for file_index, relative_path in enumerate(entry["files"], start=1):
            if relative_path in scanned_files:
                continue
            remote_path = f"{prefix}/{relative_path}"
            _LOGGER.warning(
                "Building metadata cache for %s@%s: scanning footer %d/%d (%s)",
                repo_id,
                revision[:12],
                file_index,
                len(entry["files"]),
                relative_path,
            )
            file_chunks, columns = _inspect_parquet(
                [remote_path], remote=True, max_samples=None, filesystem=filesystem
            )
            relative_chunks = [
                ParquetChunk(
                    path=relative_path,
                    row_group=chunk.row_group,
                    row_start=chunk.row_start,
                    rows=chunk.rows,
                )
                for chunk in file_chunks
            ]
            if not entry["column_names"]:
                entry["column_names"] = columns
            entry["chunks"].extend(chunk.__dict__ for chunk in relative_chunks)
            entry["scanned_files"].append(relative_path)
            entry["total_rows"] += sum(chunk.rows for chunk in relative_chunks)
            _write_manifest(manifest_path, manifest)
            _LOGGER.warning(
                "Metadata progress saved for %s: %d/%d files, %d chunks, %d samples",
                repo_id,
                len(entry["scanned_files"]),
                len(entry["files"]),
                len(entry["chunks"]),
                entry["total_rows"],
            )

        entry["complete"] = True
        _write_manifest(manifest_path, manifest)
        physical_chunks = [ParquetChunk(**chunk) for chunk in entry["chunks"]]
        _LOGGER.warning(
            "Metadata cache ready for %s: %d files, %d chunks, %d samples (%s)",
            repo_id,
            len(entry["files"]),
            len(physical_chunks),
            entry["total_rows"],
            manifest_path,
        )
        return _limit_chunks(physical_chunks, max_samples), list(entry["column_names"])


def _limit_chunks(chunks: Sequence[ParquetChunk], max_samples: int | None) -> list[ParquetChunk]:
    """Create a logical prefix view without changing cached physical metadata."""
    if max_samples is None:
        return list(chunks)
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    remaining = max_samples
    limited: list[ParquetChunk] = []
    for chunk in chunks:
        if remaining == 0:
            break
        rows = min(chunk.rows, remaining)
        limited.append(ParquetChunk(chunk.path, chunk.row_group, chunk.row_start, rows))
        remaining -= rows
    return limited


def _read_manifest(path: Path, repo_id: str) -> dict[str, Any]:
    if not path.exists():
        return {"format_version": _MANIFEST_FORMAT_VERSION, "dataset_id": repo_id, "entries": {}}
    with path.open(encoding="utf-8") as source:
        manifest = json.load(source)
    if manifest.get("format_version") != _MANIFEST_FORMAT_VERSION:
        _LOGGER.warning("Ignoring obsolete metadata cache format and rebuilding: %s", path)
        return {"format_version": _MANIFEST_FORMAT_VERSION, "dataset_id": repo_id, "entries": {}}
    if manifest.get("dataset_id") != repo_id:
        raise ValueError(f"Mismatched slow-disk metadata cache: {path}")
    return manifest


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as target:
        json.dump(manifest, target, indent=2, sort_keys=True)
        temporary_path = Path(target.name)
    os.replace(temporary_path, path)

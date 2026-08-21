import io
import json
import queue
import threading
import time
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import numpy as np
import pytest

from hf_dataset_slow_disk import Audio, Dataset, DatasetDict, concatenate_datasets, load_dataset
from hf_dataset_slow_disk import dataset as dataset_module
from hf_dataset_slow_disk.parquet_preparer import ParquetPreparer, _group_chunks_by_file
from hf_dataset_slow_disk.batch_preparer import _acquire_reorder_slot


def _wav() -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(160, dtype=np.float32), 16_000, format="WAV")
    return buffer.getvalue()


def _rename_text(row):
    """Process-pickleable test transform for heterogeneous concat schemas."""
    return {"audio": row["audio"], "transcription": row["text"]}


def _keep_transcription(row):
    """Process-pickleable identity projection for normalized speech rows."""
    return {"audio": row["audio"], "transcription": row["transcription"]}


def _mark_source_a(row):
    return {"id": row["id"], "source": "a"}


def _mark_source_b(row):
    return {"id": row["id"], "source": "b"}


def _double_batch_ids(batch):
    return {"id": [value * 2 for value in batch["id"]], "audio": batch["audio"]}


def _parquet(tmp_path):
    path = tmp_path / "samples.parquet"
    pq.write_table(pa.table({"id": list(range(12)), "audio": [_wav()] * 12}), path, row_group_size=4)
    return path


def _parquet_shards(tmp_path):
    paths = []
    for shard in range(4):
        path = tmp_path / f"samples-{shard}.parquet"
        start = shard * 4
        pq.write_table(
            pa.table({"id": list(range(start, start + 4)), "audio": [_wav()] * 4}),
            path,
            row_group_size=4,
        )
        paths.append(path)
    return paths


def test_hf_style_local_surface(tmp_path):
    dataset = load_dataset("parquet", data_files=_parquet(tmp_path), split="train", decode_audio=False)
    assert isinstance(dataset, Dataset)
    assert len(dataset) == 12
    assert dataset[0]["id"] == 0
    assert dataset[-1]["id"] == 11
    assert dataset[:2]["id"] == [0, 1]
    assert dataset["id"] == list(range(12))


def test_one_chunk_cache_and_chunk_local_shuffle(tmp_path, monkeypatch):
    dataset = Dataset.from_parquet(_parquet(tmp_path), decode_audio=False)
    calls = 0
    original = dataset._read_chunk

    def counted(index, columns=None):
        nonlocal calls
        calls += 1
        return original(index, columns)

    monkeypatch.setattr(dataset, "_read_chunk", counted)
    dataset[0]
    dataset[3]
    dataset[4]
    assert calls == 2

    monkeypatch.setattr(dataset, "_read_chunk", original)
    dataset.shuffle(seed=7)
    values = [row["id"] for row in dataset.iter_rows()]
    assert set(values) == set(range(12))
    for start in range(0, 12, 4):
        block = set(values[start : start + 4])
        assert block in ({0, 1, 2, 3}, {4, 5, 6, 7}, {8, 9, 10, 11})


def test_audio_cast_and_dataset_dict(tmp_path):
    path = _parquet(tmp_path)
    datasets = load_dataset("parquet", data_files={"train": path}, decode_audio=False)
    assert isinstance(datasets, DatasetDict)
    datasets.cast_column("audio", Audio(decode=True, sampling_rate=16_000))
    assert datasets["train"][0]["audio"]["array"].shape == (160,)


def test_max_samples_can_end_inside_a_chunk(tmp_path):
    dataset = Dataset.from_parquet(_parquet(tmp_path), decode_audio=False, max_samples=6)
    assert len(dataset) == 6
    assert dataset["id"] == list(range(6))


def test_repeat_expands_chunks_before_shuffle_and_balances_concat(tmp_path):
    path = _parquet(tmp_path)
    repeated = Dataset.from_parquet(
        path, decode_audio=False, repeat=3, batch_size=4, num_workers=1
    ).shuffle(seed=7)
    assert repeated.repeat == 3
    assert len(repeated.chunks) == 9
    assert len(repeated) == 36
    values = [row["id"] for row in repeated.iter_rows()]
    assert {value: values.count(value) for value in range(12)} == {value: 3 for value in range(12)}
    repeated.set_epoch(0)
    assert [row["id"] for row in repeated.iter_rows()] == values

    regular = load_dataset("parquet", data_files=path, split="train", decode_audio=False)
    combined = concatenate_datasets([repeated, regular], batch_size=6, num_workers=1).shuffle(seed=11)
    combined_values = [value for batch in combined for value in batch["id"]]
    assert len(combined_values) == 48
    assert {value: combined_values.count(value) for value in range(12)} == {value: 4 for value in range(12)}
    combined.close()
    repeated.close()
    regular.close()


@pytest.mark.parametrize("repeat", [0, -1, True, 1.5])
def test_repeat_requires_a_positive_integer(tmp_path, repeat):
    with pytest.raises(ValueError, match="repeat must be a positive integer"):
        Dataset.from_parquet(_parquet(tmp_path), decode_audio=False, repeat=repeat)


def test_process_prefetch_fills_bounded_batch_buffer(tmp_path):
    dataset = Dataset.from_parquet(
        _parquet(tmp_path), decode_audio=True, batch_size=3, num_workers=2, buffer_size=2
    )
    batches = list(dataset.iter_batches())
    dataset.close()
    ids = [sample_id for batch in batches for sample_id in batch["id"]]
    assert sorted(ids) == list(range(12))
    assert [len(batch["id"]) for batch in batches] == [3, 3, 3, 3]
    assert all(batch["audio"][0]["sampling_rate"] == 16_000 for batch in batches)


def test_process_prefetch_bounds_transport_queue(tmp_path):
    dataset = Dataset.from_parquet(
        _parquet(tmp_path), decode_audio=True, batch_size=3, num_workers=2, buffer_size=2
    )
    batches = dataset.iter_batches()
    next(batches)
    assert dataset._prefetch_loader is not None
    assert dataset._prefetch_loader._results._maxsize == 2
    dataset.close()


def test_process_workers_apply_batch_collate_fn(tmp_path):
    dataset = Dataset.from_parquet(
        _parquet(tmp_path), decode_audio=False, batch_size=3, num_workers=2,
        collate_fn=_double_batch_ids,
    )
    batches = list(dataset)
    dataset.close()
    assert [value for batch in batches for value in batch["id"]] == [value * 2 for value in range(12)]


def test_workers_start_only_when_batch_iteration_begins(tmp_path):
    dataset = Dataset.from_parquet(_parquet(tmp_path), decode_audio=False, batch_size=3)
    assert dataset._prefetch_loader is None

    dataset.shuffle(seed=5)
    dataset.set_epoch(2)
    dataset.set_batch_idx(1)
    assert dataset._prefetch_loader is None

    batches = dataset.iter_batches()
    assert dataset._prefetch_loader is None
    assert len(next(batches)["id"]) == 3
    assert dataset._prefetch_loader is not None
    dataset.close()


def test_natural_iteration_yields_batches_and_iter_rows_yields_samples(tmp_path):
    dataset = Dataset.from_parquet(
        _parquet(tmp_path), decode_audio=False, batch_size=5, num_workers=1
    )
    batches = list(dataset)
    assert [len(batch["id"]) for batch in batches] == [5, 5, 2]

    dataset.set_epoch(0)
    assert [row["id"] for row in dataset.iter_rows()] == list(range(12))
    dataset.close()


def test_hub_metadata_manifest_avoids_second_footer_scan(tmp_path, monkeypatch):
    parquet_path = _parquet(tmp_path)
    remote_path = "datasets/org/repo@abc/data/train.parquet"
    manifest_path = tmp_path / "org--repo.json"
    monkeypatch.setattr(dataset_module, "_manifest_path", lambda _: manifest_path)

    class Filesystem:
        glob_calls = 0

        def glob(self, pattern):
            self.glob_calls += 1
            return [remote_path]

        def open(self, path, mode):
            assert path == remote_path and mode == "rb"
            return parquet_path.open(mode)

    filesystem = Filesystem()
    first = dataset_module._load_or_create_hub_manifest(
        repo_id="org/repo",
        revision="abc",
        patterns=["data/train*.parquet"],
        prefix="datasets/org/repo@abc",
        max_samples=6,
        filesystem=filesystem,
    )
    second = dataset_module._load_or_create_hub_manifest(
        repo_id="org/repo",
        revision="abc",
        patterns=["data/train*.parquet"],
        prefix="datasets/org/repo@abc",
        max_samples=6,
        filesystem=filesystem,
    )
    larger_view = dataset_module._load_or_create_hub_manifest(
        repo_id="org/repo",
        revision="abc",
        patterns=["data/train*.parquet"],
        prefix="datasets/org/repo@abc",
        max_samples=10,
        filesystem=filesystem,
    )
    assert first == second
    assert filesystem.glob_calls == 1
    assert first[0][0].path == "data/train.parquet"
    assert sum(chunk.rows for chunk in first[0]) == 6
    assert sum(chunk.rows for chunk in larger_view[0]) == 10
    manifest = json.loads(manifest_path.read_text())
    entry = next(iter(manifest["entries"].values()))
    assert entry["total_rows"] == 12
    assert sum(chunk["rows"] for chunk in entry["chunks"]) == 12
    assert "max_samples" not in entry


def test_hub_manifest_resumes_after_interrupted_footer_scan(tmp_path, monkeypatch, caplog):
    first_path = tmp_path / "first.parquet"
    second_path = tmp_path / "second.parquet"
    pq.write_table(pa.table({"id": list(range(4))}), first_path, row_group_size=2)
    pq.write_table(pa.table({"id": list(range(4, 10))}), second_path, row_group_size=3)
    prefix = "datasets/org/resume@commit"
    remote_paths = [f"{prefix}/data/first.parquet", f"{prefix}/data/second.parquet"]
    manifest_path = tmp_path / "org--resume.json"
    monkeypatch.setattr(dataset_module, "_manifest_path", lambda _: manifest_path)

    class Filesystem:
        glob_calls = 0
        open_calls = []
        fail_second_once = True

        def glob(self, pattern):
            self.glob_calls += 1
            return remote_paths

        def open(self, path, mode):
            self.open_calls.append(path)
            if path == remote_paths[1] and self.fail_second_once:
                self.fail_second_once = False
                raise OSError("temporary footer failure")
            local_path = first_path if path == remote_paths[0] else second_path
            return local_path.open(mode)

    filesystem = Filesystem()
    options = {
        "repo_id": "org/resume",
        "revision": "commit",
        "patterns": ["data/*.parquet"],
        "prefix": prefix,
        "max_samples": None,
        "filesystem": filesystem,
    }
    with pytest.raises(OSError, match="temporary footer failure"):
        dataset_module._load_or_create_hub_manifest(**options)

    partial = json.loads(manifest_path.read_text())
    entry = next(iter(partial["entries"].values()))
    assert entry["complete"] is False
    assert entry["scanned_files"] == ["data/first.parquet"]

    chunks, columns = dataset_module._load_or_create_hub_manifest(**options)
    assert columns == ["id"]
    assert sum(chunk.rows for chunk in chunks) == 10
    assert filesystem.glob_calls == 1
    assert filesystem.open_calls.count(remote_paths[0]) == 1
    assert filesystem.open_calls.count(remote_paths[1]) == 2
    assert "Resuming metadata cache" in caplog.text


def test_remote_chunk_uses_standard_huggingface_cache(monkeypatch, tmp_path, caplog):
    cached_file = _parquet(tmp_path)
    calls = []
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **kwargs: calls.append(kwargs) or str(cached_file),
    )
    dataset = Dataset.__new__(Dataset)
    dataset._remote = True
    dataset._repo_id = "org/repo"
    dataset._revision = "abc"
    dataset._token = None
    with dataset._open("data/train.parquet") as source:
        assert source.read(4) == b"PAR1"
    assert calls == [
        {
            "repo_id": "org/repo",
            "filename": "data/train.parquet",
            "repo_type": "dataset",
            "revision": "abc",
            "token": None,
            "library_name": "hf-dataset-slow-disk",
        }
    ]
    assert "Preparing Parquet shard org/repo/data/train.parquet" in caplog.text
    assert "Parquet shard ready:" in caplog.text


def test_multiworker_output_is_deterministic_and_resumable(tmp_path):
    dataset = Dataset.from_parquet(
        _parquet_shards(tmp_path),
        decode_audio=False,
        batch_size=3,
        num_workers=3,
        buffer_size=4,
        parquet_buffer_size=2,
    ).shuffle(seed=19)
    baseline = [sample_id for batch in dataset.iter_batches() for sample_id in batch["id"]]

    dataset.set_epoch(0)
    repeated = [sample_id for batch in dataset.iter_batches() for sample_id in batch["id"]]
    assert repeated == baseline

    dataset.set_epoch(0)
    dataset.skip_batches(2)
    resumed = [sample_id for batch in dataset.iter_batches() for sample_id in batch["id"]]
    dataset.close()
    assert resumed == baseline[6:]


def test_resume_edge_cases_and_worker_count_independence(tmp_path):
    paths = _parquet_shards(tmp_path)

    def read(workers, epoch=2, skip=0):
        dataset = Dataset.from_parquet(
            paths,
            decode_audio=False,
            batch_size=3,
            num_workers=workers,
            buffer_size=2,
            parquet_buffer_size=1,
        ).shuffle(seed=23)
        dataset.set_epoch(epoch)
        dataset.skip_batches(skip)
        values = [sample_id for batch in dataset.iter_batches() for sample_id in batch["id"]]
        dataset.close()
        return values

    baseline = read(workers=1)
    assert read(workers=3) == baseline
    assert read(workers=2, skip=0) == baseline
    assert read(workers=3, skip=5) == baseline[15:]
    assert read(workers=2, skip=6) == []
    assert read(workers=3, epoch=3) != baseline


def test_skip_batches_rejects_negative_count(tmp_path):
    dataset = Dataset.from_parquet(_parquet(tmp_path), decode_audio=False)
    with pytest.raises(ValueError, match="non-negative"):
        dataset.skip_batches(-1)
    dataset.close()


def test_set_batch_idx_contract_including_partial_final_batch(tmp_path):
    dataset = Dataset.from_parquet(
        _parquet(tmp_path), decode_audio=False, max_samples=10, batch_size=4
    )
    dataset.set_epoch(0)
    dataset.set_batch_idx(2)
    assert [value for batch in dataset.iter_batches() for value in batch["id"]] == [8, 9]
    assert dataset.batch_idx == 3

    dataset.set_epoch(0)
    dataset.set_batch_idx(3)
    assert list(dataset.iter_batches()) == []
    with pytest.raises(ValueError, match="between 0 and 3"):
        dataset.set_batch_idx(4)
    dataset.close()


def test_grouping_preserves_nonconsecutive_artifact_order():
    class FakeDataset:
        batch_size = 8
        _skip_batches = 0
        _chunk_order = [0, 1, 2]
        chunks = [
            SimpleNamespace(path="a.parquet", rows=1),
            SimpleNamespace(path="b.parquet", rows=1),
            SimpleNamespace(path="a.parquet", rows=1),
        ]

        def _chunk_artifact_key(self, index):
            return (self.chunks[index].path,)

    groups = _group_chunks_by_file(FakeDataset())
    assert [[chunk.chunk_index for chunk in group] for group in groups] == [[0], [1], [2]]


def test_concat_is_deterministic_resumable_and_worker_independent(tmp_path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()
    left_path = left_dir / "samples.parquet"
    right_path = right_dir / "samples.parquet"
    pq.write_table(pa.table({"id": list(range(7)), "audio": [_wav()] * 7}), left_path, row_group_size=3)
    pq.write_table(
        pa.table({"id": list(range(100, 111)), "audio": [_wav()] * 11}),
        right_path,
        row_group_size=4,
    )

    def read(workers, batch_idx=0):
        left = Dataset.from_parquet(left_path, decode_audio=False)
        right = Dataset.from_parquet(right_path, decode_audio=False)
        combined = concatenate_datasets(
            [left, right], batch_size=4, num_workers=workers, buffer_size=3
        ).shuffle(seed=91)
        combined.set_epoch(2)
        combined.set_batch_idx(batch_idx)
        values = [value for batch in combined.iter_batches() for value in batch["id"]]
        combined.close()
        left.close()
        right.close()
        return values

    baseline = read(1)
    assert len(baseline) == 18
    assert set(baseline) == set(range(7)) | set(range(100, 111))
    assert read(3) == baseline
    assert read(2, batch_idx=2) == baseline[8:]


def test_sample_mixing_uses_final_batch_plans_without_source_pending(tmp_path):
    left_path = tmp_path / "left-audio.parquet"
    right_path = tmp_path / "right-audio.parquet"
    pq.write_table(
        pa.table({"id": list(range(12)), "audio": [_wav()] * 12}),
        left_path,
        row_group_size=12,
    )
    pq.write_table(
        pa.table({"id": list(range(100, 112)), "audio": [_wav()] * 12}),
        right_path,
        row_group_size=12,
    )
    left = Dataset.from_parquet(left_path, batch_size=3)
    right = Dataset.from_parquet(right_path, batch_size=3)
    combined = concatenate_datasets(
        [left, right], batch_size=3, num_workers=1, buffer_size=2
    ).shuffle(seed=13)

    batch = combined.get()

    assert len(batch["id"]) == 3
    assert all(audio["array"].shape == (160,) for audio in batch["audio"])
    assert combined._prefetch_loader is not None
    assert not hasattr(combined._prefetch_loader, "_source_pending")
    combined.close()
    left.close()
    right.close()


def test_concat_chunk_shuffle_can_disable_sample_mixing(tmp_path):
    paths = _parquet_shards(tmp_path)[:2]
    sources = [Dataset.from_parquet(path, decode_audio=False, batch_size=2) for path in paths]
    combined = concatenate_datasets(sources, batch_size=2, num_workers=1, buffer_size=1)
    combined.shuffle(seed=7, sample_mixing=False)

    assert combined._sample_mixing is False
    assert sorted(sample_id for batch in combined for sample_id in batch["id"]) == list(range(8))

    combined.close()
    for source in sources:
        source.close()


def test_nested_concat_matches_flat_concat(tmp_path):
    paths = _parquet_shards(tmp_path)[:3]
    sources = [Dataset.from_parquet(path, decode_audio=False, batch_size=2) for path in paths]
    nested_child = concatenate_datasets(sources[:2], num_workers=1)
    nested = concatenate_datasets([nested_child, sources[2]], num_workers=1).shuffle(seed=17)
    flat = concatenate_datasets(sources, num_workers=1).shuffle(seed=17)
    nested.set_epoch(4)
    flat.set_epoch(4)
    assert nested.fingerprint == flat.fingerprint
    assert [batch["id"] for batch in nested.iter_batches()] == [
        batch["id"] for batch in flat.iter_batches()
    ]
    nested.close()
    flat.close()
    nested_child.close()
    for source in sources:
        source.close()


def test_concat_transform_fns_normalize_incompatible_schemas(tmp_path):
    left_path = tmp_path / "left.parquet"
    right_path = tmp_path / "right.parquet"
    pq.write_table(
        pa.table({"audio": [_wav()] * 3, "text": ["vi-0", "vi-1", "vi-2"]}),
        left_path,
        row_group_size=2,
    )
    pq.write_table(
        pa.table({"audio": [_wav()] * 3, "transcription": ["en-0", "en-1", "en-2"]}),
        right_path,
        row_group_size=2,
    )
    left = Dataset.from_parquet(left_path, decode_audio=False)
    right = Dataset.from_parquet(right_path, decode_audio=False)
    combined = concatenate_datasets(
        [left, right],
        transform_fns=[_rename_text, _keep_transcription],
        column_names=["audio", "transcription"],
        batch_size=4,
        num_workers=2,
    )
    assert left._prefetch_loader is None
    assert right._prefetch_loader is None
    batches = list(combined.iter_batches())
    assert left._prefetch_loader is None
    assert right._prefetch_loader is None
    assert combined.column_names == ["audio", "transcription"]
    assert {text for batch in batches for text in batch["transcription"]} == {
        "vi-0", "vi-1", "vi-2", "en-0", "en-1", "en-2"
    }
    combined.close()
    left.close()
    right.close()


def test_concat_shuffle_mixes_samples_by_remaining_row_ratio_and_resumes(tmp_path):
    left_path = tmp_path / "large.parquet"
    right_path = tmp_path / "small.parquet"
    pq.write_table(pa.table({"id": list(range(925))}), left_path, row_group_size=100)
    pq.write_table(pa.table({"id": list(range(10_000, 10_075))}), right_path, row_group_size=75)

    def read(workers, batch_idx=0):
        left = Dataset.from_parquet(left_path, audio_column=None, batch_size=8)
        right = Dataset.from_parquet(right_path, audio_column=None, batch_size=8)
        combined = concatenate_datasets(
            [left, right],
            transform_fns=[_mark_source_a, _mark_source_b],
            column_names=["id", "source"],
            batch_size=8,
            num_workers=workers,
            buffer_size=8,
        ).shuffle(seed=42)
        combined.set_epoch(3)
        combined.set_batch_idx(batch_idx)
        rows = [
            (sample_id, source)
            for batch in combined
            for sample_id, source in zip(batch["id"], batch["source"], strict=True)
        ]
        combined.close()
        left.close()
        right.close()
        return rows

    baseline = read(workers=1)
    first_ten_batches = baseline[:80]
    assert any(source == "b" for _, source in first_ten_batches)
    assert sum(source == "a" for _, source in baseline) == 925
    assert sum(source == "b" for _, source in baseline) == 75
    assert read(workers=3) == baseline
    assert read(workers=2, batch_idx=5) == baseline[40:]


def test_repeated_skip_and_partial_max_samples_resume(tmp_path):
    dataset = Dataset.from_parquet(
        _parquet(tmp_path),
        decode_audio=False,
        max_samples=10,
        batch_size=4,
        num_workers=2,
    ).shuffle(seed=31)
    baseline = [sample_id for batch in dataset.iter_batches() for sample_id in batch["id"]]
    dataset.skip_batches(1)
    assert [sample_id for batch in dataset.iter_batches() for sample_id in batch["id"]] == baseline[4:]
    dataset.skip_batches(2)
    assert [sample_id for batch in dataset.iter_batches() for sample_id in batch["id"]] == baseline[8:]
    dataset.close()


def test_parquet_preparer_error_cannot_deadlock_close():
    class BrokenDataset:
        batch_size = 8
        _skip_batches = 0
        _chunk_order = [0]
        chunks = [SimpleNamespace(path="broken.parquet", rows=1)]

        def _prepare_parquet(self, path):
            raise OSError(path)

    prepared = queue.Queue(maxsize=1)
    results = queue.Queue(maxsize=1)
    results.put(("batch", {}))
    preparer = ParquetPreparer(BrokenDataset(), prepared, results, num_consumers=1)
    preparer.start()
    time.sleep(0.05)
    preparer.close()
    assert not preparer._thread.is_alive()


def test_reorder_wait_stops_when_sequence_becomes_expected():
    class ExpectedSequence:
        value = 0

        def __init__(self):
            self.lock = threading.Lock()

        def get_lock(self):
            return self.lock

    class SaturatedSlots:
        def __init__(self):
            self.waiting = threading.Event()
            self.semaphore = threading.BoundedSemaphore(1)
            self.semaphore.acquire()

        def acquire(self, timeout=None):
            self.waiting.set()
            return self.semaphore.acquire(timeout=timeout)

        def release(self):
            self.semaphore.release()

    expected = ExpectedSequence()
    slots = SaturatedSlots()
    acquired = []
    worker = threading.Thread(
        target=lambda: acquired.append(_acquire_reorder_slot(1, slots, expected)),
        daemon=True,
    )
    worker.start()
    assert slots.waiting.wait(timeout=1)
    assert worker.is_alive()

    with expected.get_lock():
        expected.value = 1
    worker.join(timeout=0.5)

    assert not worker.is_alive()
    assert acquired == [False]
    slots.release()

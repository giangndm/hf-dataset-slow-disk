import io
import queue
import time
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import numpy as np
import pytest

from hf_dataset_slow_disk import Audio, Dataset, DatasetDict, load_dataset
from hf_dataset_slow_disk import dataset as dataset_module
from hf_dataset_slow_disk.parquet_preparer import ParquetPreparer


def _wav() -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(160, dtype=np.float32), 16_000, format="WAV")
    return buffer.getvalue()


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
    values = [row["id"] for row in dataset]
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
    assert first == second
    assert filesystem.glob_calls == 1
    assert first[0][0].path == "data/train.parquet"


def test_remote_chunk_uses_standard_huggingface_cache(monkeypatch, tmp_path):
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

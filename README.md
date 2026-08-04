# hf-dataset-slow-disk

`hf-dataset-slow-disk` is a map-style Parquet dataset library for HDDs, network
file systems, and other storage where random reads are expensive. Its API is
intentionally similar to Hugging Face `datasets`, while its I/O strategy favors
sequential chunk access and bounded memory usage.

```python
from hf_dataset_slow_disk import load_dataset

dataset = load_dataset("org/repo", split="train", num_workers=1, buffer_size=8)
dataset.shuffle(seed=42)

print(dataset.get())
print(len(dataset))
dataset.close()
```

## How it differs from Hugging Face Datasets

The library makes the following deliberate tradeoffs:

- It supports Parquet datasets only.
- Startup reads Parquet footer metadata instead of materializing the dataset.
- A Parquet row group is treated as one I/O chunk.
- Synchronous access caches only the current chunk in RAM.
- `shuffle()` changes the chunk order and shuffles rows only within each chunk.
- It does not create a full-dataset Arrow cache on the slow disk.
- Background processes can download and decode chunks into a bounded batch
  buffer.

## Development setup

```bash
uv sync
uv run pytest -q
uv run python examples/basic.py
```

## Loading a Hub dataset

```python
from hf_dataset_slow_disk import load_dataset

dataset = load_dataset(
    "capleaf/viVoice",
    split="train",
    max_samples=10_000,
    decode_audio=True,
)
```

The first metadata scan uses range requests through `HfFileSystem`. Its default
block size is 5 MiB and can be changed with `block_size`:

```python
dataset = load_dataset(
    "capleaf/viVoice",
    split="train",
    block_size=10 * 1024 * 1024,
)
```

The effective chunk size is determined by the Parquet producer's row-group
size. Each row group should fit in the available worker memory.

### Metadata and Parquet caches

Footer metadata and the chunk index are stored separately at:

```text
~/.cache/huggingface/slow_disk_cache/<namespace>--<dataset>.json
```

The manifest is keyed by the resolved Hub commit, file patterns, and
`max_samples`. Repeated loads reuse it instead of opening every remote Parquet
footer again.

Parquet files are **not** stored in this custom directory. When a worker first
needs a chunk, the complete containing Parquet file is downloaded with
`hf_hub_download(repo_type="dataset")`. It therefore uses the normal Hugging
Face Hub cache:

```text
~/.cache/huggingface/hub/
└── datasets--<namespace>--<dataset>/
    ├── blobs/
    ├── refs/
    └── snapshots/<commit>/data/*.parquet
```

This reuses Hugging Face's standard deduplication, file locks, resumable
`.incomplete` downloads, and snapshot layout. If a Parquet shard is already in
the Hub cache, the worker opens it locally; otherwise it downloads the shard
once and then reads the requested row group from the cached local file.

## Loading local Parquet files

```python
from hf_dataset_slow_disk import load_dataset

dataset = load_dataset(
    "parquet",
    data_files="samples.parquet",
    split="train",
    decode_audio=False,
)
print(dataset[0])
```

A mapping of split names creates a `DatasetDict`:

```python
datasets = load_dataset(
    "parquet",
    data_files={
        "train": "train.parquet",
        "validation": "validation.parquet",
    },
    decode_audio=False,
)
```

## Integrated background download and audio decoding

Prefetch is an integrated part of every `Dataset`. Configure it when loading
the dataset; background workers start immediately and begin filling the bounded
batch queue:

```python
from hf_dataset_slow_disk import load_dataset

dataset = load_dataset(
    "capleaf/viVoice",
    split="train",
    batch_size=8,
    num_workers=4,
    parquet_buffer_size=2,
    buffer_size=8,
    decode_audio=True,
)

try:
    for batch in dataset.iter_batches():
        train_step(batch)
finally:
    dataset.close()
```

The pipeline keeps preparation stages isolated:

```text
ParquetPreparer download thread
  -> standard Hugging Face Hub cache
  -> prepared-Parquet queue
  -> batch worker processes
  -> decoded-batch queue
  -> Dataset.get()
```

`ParquetPreparer` only resolves upcoming shards into the standard Hugging Face
cache. Its queue holds at most `parquet_buffer_size` local files, so the next
Parquet shard can download while workers process the current shard. Batch
workers never perform network I/O: they wait for a prepared local path, read
its row groups, decode the configured audio column, and fill the queue bounded
by `buffer_size` batches.

The defaults are:

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `batch_size` | `8` | Samples returned by each `get()` call |
| `num_workers` | `1` | Background Parquet-read/audio-decode processes |
| `buffer_size` | `8` | Maximum number of prefetched batches |
| `parquet_buffer_size` | `2` | Maximum downloaded-ahead Parquet files |

You can also consume batches explicitly. `get()` waits when the integrated
buffer does not yet contain a complete batch:

```python
batch = dataset.get()
```

`get()` blocks when fewer than `batch_size` decoded samples are available. The
consumer joins partial batches across chunk boundaries, so only the final batch
of the complete dataset can contain fewer samples.

The first call may still wait for worker startup and the first chunk download.
Later calls can return immediately when training is slower than background data
preparation and the buffer remains populated.

On platforms that use the multiprocessing `spawn` method, create datasets
inside the standard Python entry-point guard:

```python
def main():
    dataset = load_dataset("org/repo", split="train")
    try:
        train(dataset)
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
```

## Benchmarking prefetch performance

The viVoice benchmark uses a fixed batch size of 8:

```bash
uv run python examples/benchmark_vivoice.py \
  --samples 1024 \
  --workers 4 \
  --parquet-buffer-size 2 \
  --buffer-size 8 \
  --training-seconds 1 \
  --log-every 10
```

For every batch, the benchmark:

1. Sleeps for `--training-seconds` to simulate model computation.
2. Calls `dataset.get()`.
3. Measures only the time spent waiting for the batch.
4. Reports the latest `get()` latency and cumulative data-retrieval throughput.

This separates training time from data stalls and shows whether the background
workers can keep the training process supplied with decoded samples.

## Shuffle and epochs

```python
dataset = load_dataset(
    "capleaf/viVoice",
    split="train",
    num_workers=4,
    buffer_size=8,
).shuffle(seed=42)

for epoch in range(num_epochs):
    dataset.set_epoch(epoch)
    for batch in dataset.iter_batches():
        train_step(batch)

dataset.close()
```

`set_epoch(epoch)` deterministically changes the chunk schedule and the order
of rows inside each chunk. It automatically restarts the integrated workers so
they fill the buffer using the new schedule.

## Deterministic shuffle and exact resume

The output order is deterministic even when `num_workers > 1`. Every scheduled
row group receives a monotonically increasing sequence number. Workers may
finish out of order, but the pipeline releases fragments to the batch assembler
only in sequence order. A bounded semaphore limits out-of-order fragments, while
the next required sequence can always enter the result queue to avoid deadlock.
Worker timing therefore does not change sample or batch order or bypass the
configured memory bound.

For a fixed dataset revision and configuration, sample order is determined by:

- the resolved Hub commit revision;
- selected files, split, and `max_samples`;
- `seed` and `epoch`;
- chunk and within-chunk shuffle settings;
- `batch_size`;
- the installed library version.

`num_workers`, `buffer_size`, and `parquet_buffer_size` affect throughput and
memory usage, but not output order.

Save the following values in a training checkpoint:

```python
dataset_state = {
    "revision": dataset.revision,
    "seed": dataset.seed,
    "epoch": epoch,
    "completed_batches": completed_batches,
    "batch_size": dataset.batch_size,
}
```

Resume from the first unconsumed batch as follows:

```python
dataset = load_dataset(
    "capleaf/viVoice",
    split="train",
    revision=checkpoint["dataset"]["revision"],
    seed=checkpoint["dataset"]["seed"],
    batch_size=checkpoint["dataset"]["batch_size"],
    num_workers=4,              # May differ from the original run.
    parquet_buffer_size=2,      # May differ from the original run.
    buffer_size=8,              # May differ from the original run.
).shuffle(seed=checkpoint["dataset"]["seed"])

dataset.set_epoch(checkpoint["dataset"]["epoch"])
dataset.skip_batches(checkpoint["dataset"]["completed_batches"])

try:
    for batch in dataset.iter_batches():
        train_step(batch)
finally:
    dataset.close()
```

`skip_batches(n)` treats `n` as an absolute offset from the beginning of the
current epoch. It restarts the pipeline and skips exactly `n * batch_size`
samples in deterministic output order. Completely skipped chunks are neither
downloaded nor decoded. If the offset lands inside a shuffled chunk, the worker
reconstructs the same deterministic row order, removes the consumed prefix,
and decodes only the remaining audio.

Important resume rules:

- Call `set_epoch()` before `skip_batches()` because changing the epoch resets
  the skip offset to zero.
- Count a batch as completed only after the training step and checkpoint state
  that must be atomic with it have succeeded.
- `len(dataset)` remains the full epoch size; it is not reduced by
  `skip_batches()`.
- Skipping past the final batch produces an exhausted iterator.
- Changing the dataset revision, seed, selected files, `max_samples`, shuffle
  flags, or batch size invalidates an exact-resume offset.

## Public API

The main public objects are:

- `load_dataset`
- `Dataset` and `ChunkedDataset`
- `DatasetDict`
- `Audio`
- `cast_column()`
- `shuffle()` and `set_epoch()`
- `skip_batches()` for deterministic resume
- Indexing, slicing, and `iter_chunks()`
- Integrated blocking `get()` and `iter_batches()`

## Building and publishing

Build the wheel and source distribution:

```bash
uv build
```

Validate the artifacts:

```bash
uv run --with twine twine check dist/*
```

Publish the package to PyPI:

```bash
uv publish
```

# Slow-Disk Runtime and Caching

## Design Philosophy

The runtime treats slow storage as a sequential stream, not as a random-access
database. Its central rule is to keep physical I/O coarse and sequential while
making training consumption fine-grained and asynchronous.

Algorithmically, Parquet row groups are indexed as immutable chunks. A lazy
schedule chooses chunk order, workers materialize chunks ahead of demand, and a
bounded reorder stage preserves deterministic output. Batch assembly may cross
chunk boundaries without changing the physical read unit.

For I/O, one preparation thread resolves complete Parquet shards through the
standard Hugging Face cache. A shared process pool then reads row groups and
decodes audio. Prepared-file and decoded-batch queues provide backpressure, so
download-ahead and memory use remain bounded. Metadata is stored separately in
an incremental general manifest, allowing scheduling and resume decisions
without downloading sample data.

This document describes how the library limits random I/O, memory use, and
foreground training stalls.

## Storage model

The library supports Parquet datasets from local paths and the Hugging Face
Hub. A Parquet row group is the physical I/O chunk. Each source cursor reads
its shuffled chunks sequentially; the library does not build a full Arrow copy
of the dataset on the slow disk.

```python
from hf_dataset_slow_disk import load_dataset

dataset = load_dataset(
    "capleaf/viVoice",
    split="train",
    batch_size=8,
    num_workers=2,
    buffer_size=8,
    parquet_buffer_size=2,
)
```

Local Parquet uses the same runtime:

```python
dataset = load_dataset(
    "parquet",
    data_files="samples.parquet",
    split="train",
    decode_audio=False,
)
```

## Lazy pipeline

Metadata-only operations do not create workers:

```text
load_dataset -> shuffle -> set_epoch -> set_batch_idx
```

The first `get()` call or first advancement of `for batch in dataset` starts:

```text
Parquet preparation thread
  -> Hugging Face cache/local path
  -> bounded prepared-file queue
  -> shared decode worker processes
  -> bounded decoded-row/batch queues
  -> get()
```

This matters for concatenation: input datasets remain metadata-only, and only
the concat dataset creates a worker pipeline.

When concatenation uses sample mixing, the runtime instead submits one planned
final batch at a time directly to a decode worker. It does not retain decoded
per-source row queues.

## Runtime settings

| Parameter | Default | Purpose |
| --- | ---: | --- |
| `batch_size` | `8` | Samples returned by `get()` |
| `num_workers` | `1` | Parquet-read and audio-decode processes |
| `buffer_size` | `8` | Decoded batches buffered ahead |
| `parquet_buffer_size` | `2` | Prepared Parquet files buffered ahead |

Only the final epoch batch may contain fewer than `batch_size` samples. A
row group should fit in the memory available to one worker.

## General metadata cache

Hub row-group metadata is stored at:

```text
~/.cache/huggingface/slow_disk_cache/<namespace>--<dataset>.json
```

The manifest is keyed by immutable revision and file patterns. It contains the
ordered files, row-group chunks, rows per chunk, columns, and total rows. It is
independent of `batch_size`, `max_samples`, worker counts, and shuffle state.

The first build scans Parquet footers using range reads. Progress is written
atomically after every file. If interrupted, the next load resumes from the
first unfinished footer. Cache format v3 intentionally rebuilds older formats.

`max_samples` creates a logical prefix view of the cached physical manifest; it
does not create another metadata entry.

## Parquet cache and logs

Remote shards use the standard Hugging Face cache:

```text
~/.cache/huggingface/hub/datasets--<namespace>--<dataset>/
```

Only shards required by the active schedule and download-ahead window are
resolved. The library logs:

- metadata cache hits, rebuilds, footer progress, and saved checkpoints;
- lazy worker startup;
- each Parquet shard before cache resolution/download;
- the local path when the shard is ready.

## Audio decoding

Audio is decoded inside workers, before transformed rows enter the decoded
buffer. `sampling_rate` validates the source rate; the library does not
resample implicitly.

An optional `collate_fn` runs on decoded column-oriented work produced inside
each worker. It must be process-pickleable and preserve column names, order,
and row count. For sample-mixed concatenation it receives the final mixed
batch; otherwise it receives a fragment of at most `batch_size` rows that
follows Parquet row-group boundaries. Expensive state should be initialized
lazily per worker with internal threads limited to avoid oversubscription.

```python
from hf_dataset_slow_disk import Audio

dataset.cast_column("audio", Audio(sampling_rate=16_000, decode=True))
```

## Multiprocessing lifecycle

Always close consumed datasets. On platforms using multiprocessing `spawn`,
construct and consume datasets under the Python entry-point guard:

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

See [shuffle and resume](shuffle.md) and [concatenation](concat.md).

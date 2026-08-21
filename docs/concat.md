# Concatenated Dataset Design

## Design Philosophy

Concat behaves as one dataset, not as a collection of independently running
loaders. Input datasets contribute immutable source metadata, while the concat
object owns one lazy downloader, one worker pool, and one bounded output
pipeline. This keeps resource use controlled even when the source count grows.

Algorithmically, each source exposes a logical batch-size-one cursor over its
own deterministic chunk-local order. A counter-based weighted selector chooses
one source for every global sample using a Fenwick tree of remaining row
counts. Selection is without replacement, so source proportions emerge from
their real sizes and every row appears exactly once. Per-source transforms
normalize rows before the global batch assembler consumes them.

For I/O, physical Parquet row groups remain atomic. Workers decode whole chunks
into bounded per-source queues; selecting a different source consumes an
already prepared logical row rather than issuing a random disk read. Only
shards needed by the upcoming selector window are resolved through the shared
Hugging Face cache. Resume replays source choices in memory and seeks each
source cursor independently before any I/O begins.

See also [slow-disk runtime](slow_disk.md) and
[deterministic shuffle and resume](shuffle.md).

## Status

Implemented. General manifests, concat source specs, transforms, lazy workers,
sample-level weighted selection, per-source decoded-row queues, and exact
deterministic resume follow the architecture below.

## Problem

The library needs to concatenate an arbitrary number of local and Hugging Face
Parquet datasets while preserving the slow-storage properties of a single
dataset:

- bounded memory;
- sequential Parquet access;
- download-ahead through the standard Hugging Face cache;
- deterministic shuffle with any batch-worker count;
- exact resume through `set_epoch()` and `set_batch_idx()`;
- the same public lifecycle as `Dataset`.

Input datasets can have different total sizes, Parquet shard sizes, and row
group sizes. Concatenation must not create one worker pool or one buffer per
input dataset.

## Goals

- Expose a `ConcatDataset` through `concatenate_datasets()`.
- Preserve every input sample exactly once per epoch.
- Mix sources according to a deterministic scheduling strategy.
- Keep every physical Parquet row group atomic for I/O locality.
- Use one shared Parquet preparer, batch-worker pool, and batch buffer.
- Support nested concatenation by flattening source descriptors.
- Make exact resume independent of worker and buffer counts.
- Fail fast when input schemas are incompatible.
- Avoid any hard-coded limit on the number of input datasets.

## Non-goals

- Globally uniform sample-level shuffle across physical chunks.
- Automatic oversampling or undersampling. Use ``repeat=N`` when loading a
  source to intentionally repeat each of its chunks before concatenation.
- Automatic column unions or missing-value insertion.
- Implicit audio resampling.
- Simultaneously retaining decoded data from an unbounded number of chunks.

Global batches may mix sources, but rows within each source still follow that
source's chunk-local order. Physical chunks remain atomic I/O units and decoded
per-source queues bridge the difference between chunk reads and sample-level
source selection.

## Public API

```python
from hf_dataset_slow_disk import concatenate_datasets, load_dataset

vivoice = load_dataset("capleaf/viVoice", split="train")
other = load_dataset("org/other-audio", split="train", repeat=3)
local = load_dataset("parquet", data_files="local.parquet", split="train")

dataset = concatenate_datasets(
    [vivoice, other, local],
)

dataset.shuffle(seed=42)
dataset.set_epoch(3)
dataset.set_batch_idx(12_000)

try:
    for batch in dataset:
        train_step(batch)
finally:
    dataset.close()
```

`ConcatDataset` must provide the same operational surface as `Dataset`:

```python
len(dataset)
dataset.get()
dataset.iter_batches()  # Explicit alias for iterating batches.
dataset.iter_rows()     # Synchronous individual rows.
dataset.shuffle(seed)
dataset.set_epoch(epoch)
dataset.set_batch_idx(batch_idx)
dataset.close()
```

Natural iteration yields mixed batches for both dataset types:

```python
for batch in dataset:
    train_step(batch)
```

The following configuration and state must also remain available:

```python
dataset.seed
dataset.epoch
dataset.batch_idx
dataset.batch_size
dataset.column_names
dataset.features
dataset.revision
```

For a concatenated dataset, `revision` is the concatenation fingerprint and
`source_fingerprints` exposes the ordered source identities.

## Architecture

```text
DatasetSource 0 --+
DatasetSource 1 --+--> ConcatSchedule
DatasetSource N --+         |
                            v
                     ParquetPreparer
                            |
                            v
                  prepared-Parquet queue
                            |
                            v
                  shared BatchPreparer pool
                            |
                            v
                  deterministic reorder gate
                            |
                            v
                       batch buffer
                            |
                            v
                    ConcatDataset.get()
```

The concatenated dataset owns exactly one runtime pipeline. Input datasets
contribute immutable source metadata; their existing pipelines must not be
nested inside the concatenated runtime.

## Source descriptor

Each flattened input becomes a source descriptor:

```python
DatasetSource(
    source_id=...,
    source_fingerprint=...,
    repo_id=...,
    revision=...,
    chunks=...,
    column_names=...,
    features=...,
    audio_column=...,
    decode_audio=...,
    sampling_rate=...,
)
```

`source_id` identifies one occurrence in the concatenation. The same physical
dataset may appear more than once and must then produce multiple logical source
instances while still sharing Hugging Face cache files.

Nested concatenations are flattened:

```python
ab = concatenate_datasets([a, b])
abcd = concatenate_datasets([ab, c, d])
```

The second expression has the source list `[a, b, c, d]`; it does not create a
pipeline containing another pipeline.

## Schema contract

Without transforms, the first implementation uses strict schema compatibility.
Every source must have:

- the same ordered column names;
- compatible feature types;
- the same configured audio column;
- the same audio decode setting;
- the same required sampling rate;
- compatible row value types.

Heterogeneous sources may instead provide one process-pickleable
`transform_fn(row)` per source plus explicit shared `column_names`. Each
transform runs inside a background worker after audio decoding and must return
exactly the declared columns. This supports deterministic renaming and
projection without materializing a transformed dataset.

An incompatible untransformed source raises an error during concatenation,
before any worker is started. Automatic column union, `None` filling, and
resampling remain excluded because they can silently change the training
contract.

## Deterministic sample scheduling

Concat shuffle operates at sample granularity. Physical row groups remain the
unit of I/O, but they are not the unit of global output ordering.

Each source owns a logical row cursor. It behaves like a batch-size-one stream:

```text
SourceCursor 0 --+
SourceCursor 1 --+--> SampleSourceSelector --> global batch assembler
SourceCursor N --+
```

This is a logical abstraction only. The implementation must not create one
worker pool, downloader, or decoded-batch queue per source. All cursors share
the concat downloader, worker pool, and bounded decoded-row buffers.

Scheduling has two independent deterministic layers:

1. Each source shuffles its physical chunks and rows within each chunk.
2. The global selector chooses one source for every output sample.

For global sample position `k`, source selection uses:

```text
total = sum(remaining_rows)
r = stable_uint(seed, epoch, "source-selector", k) mod total
source = first Fenwick prefix sum greater than r
remaining_rows[source] -= 1
```

This is sampling without replacement from the multiset of source labels. Every
row occurs exactly once, no source is over- or under-sampled, and the chance of
selecting a source at each position equals its current share of remaining rows.

Per-source seeds are derived from stable values:

```text
stable_hash(global_seed, epoch, source_fingerprint, source_instance_id)
```

Python's built-in `hash()` must not be used because its result is randomized
between processes. The scheduler should use a stable cryptographic hash or a
documented counter-based pseudorandom generator.

Within each source, selected samples consume the next row from that source's
cursor. A source cursor reads shuffled chunks sequentially and therefore never
requires random sample reads from its slow disk.

## Default strategy: `weighted_samples`

The default chooses a source independently for every output sample, in
proportion to its number of remaining rows:

```text
weight(source) = unscheduled rows in that source
```

For example:

```text
source A: 90,000 rows -> approximately 90% selection probability
source B:  9,000 rows -> approximately  9% selection probability
source C:  1,000 rows -> approximately  1% selection probability
```

Once selected, a source contributes exactly one next logical row. Every source
eventually reaches zero weight and every sample occurs exactly once.

Use a Fenwick tree over source weights so the scheduler supports a large number
of sources efficiently:

```text
build weights:       O(number of sources)
select a source:     O(log number of sources)
update source rows:  O(log number of sources)
select one sample:   O(log number of sources)
produce one batch:  O(batch_size * log number of sources)
```

The selector is lazy and does not materialize a full sample schedule. Its base
state uses `O(number of sources)` memory in addition to source chunk metadata.

For example, viVoice with 887,772 rows and HeySQuAD train with 71,990 rows has
an epoch ratio of approximately 92.5% to 7.5%. A batch of eight will commonly
contain seven or eight viVoice rows and zero or one HeySQuAD row. The contract
preserves the ratio statistically; it does not force every batch to contain
every source.

## Runtime demand and buffering

The selector plans up to four final mixed batches ahead. A demand dispatcher
counts the rows required from each source and requests only the physical chunks
needed to satisfy those plans. This window is currently an internal constant;
making it configurable is intentionally deferred until its memory behaviour is
validated in production.

```text
sample selector plan
        |
        v
per-source row locators
        |
        v
shared Parquet cache -> one worker task per mixed batch
                              |
                              v
              final mixed batch, decoded on demand
```

Workers may finish out of order. Results are reordered by mixed-batch sequence,
so worker timing cannot affect output.

No decoded per-source pending queue is retained. Once a final batch is returned
to the consumer, its waveforms are eligible for release. Arrow may still need
to materialize one physical row group while selecting rows; this encoded-table
overhead is separate from decoded-waveform memory.

`transform_fn` runs in the worker after a selected row is decoded and before it
is inserted into the final mixed batch. The batch therefore exposes the
declared concat schema.

## Slow-disk locality

Sample-level source mixing does not create a full-epoch random-read schedule.
Each source cursor still advances through its shuffled row groups sequentially.
A batch can touch several row groups, and a later batch may reopen a row group
if its source cursor is still within it; this is the deliberate I/O tradeoff
that prevents retaining decoded audio not selected for the current batch.

Only files required by the upcoming selector window are downloaded. Fully
skipped source prefixes and sources not present in the current window are not
downloaded merely to build the global order.

## Batch assembly

For each batch, the selector first produces up to `batch_size` source IDs and
their next row locators. A worker materializes those rows and emits them in
exactly that selector order.

One batch may therefore join rows across:

- row-group boundaries;
- Parquet file boundaries;
- source dataset boundaries.

Every non-final batch contains exactly `batch_size` rows. Only the final batch
of the complete concatenated epoch may be smaller.

## Exact resume

Resume uses two public coordinates only:

```python
dataset.set_epoch(epoch)
dataset.set_batch_idx(batch_idx)
```

`batch_idx` is the zero-based index of the next batch to return in the selected
epoch. It is an absolute position, not an amount added to the current position.
`set_epoch()` resets `batch_idx` to zero; callers restoring a checkpoint should
therefore call `set_epoch()` before `set_batch_idx()`.

Internally, the pipeline converts the next batch index into a global sample
offset:

```text
rows_to_skip = batch_idx * batch_size
```

To restore a position, the selector replays only source-label decisions for the
skipped prefix. This performs no Parquet I/O and no audio decoding. Replay
produces `consumed_rows[source]` for every source. Each source cursor then seeks
to that logical row using its shuffled chunk prefix offsets, omitting fully
consumed chunks and applying a row offset to the first partial chunk.

The first implementation may replay in
`O(batch_idx * batch_size * log(number_of_sources))` CPU time. A later internal
selector checkpoint index may accelerate large offsets, but it must remain a
transparent cache: the public checkpoint still contains only `epoch` and
`batch_idx`, and deleting the internal index cannot change output.

The valid range is:

```text
0 <= batch_idx <= ceil(total_rows / batch_size)
```

The upper bound naturally represents an exhausted epoch, including an epoch
whose final batch is partial. A value above the upper bound raises
`ValueError`. No separate consumed-row or epoch-completion state is exposed.

Changing `num_workers`, `buffer_size`, or `parquet_buffer_size` must not affect
output order or invalidate resume.

## Checkpoint contract

A training checkpoint must persist at least:

```python
dataset_state = {
    "concat_fingerprint": dataset.fingerprint,
    "source_fingerprints": dataset.source_fingerprints,
    "shuffle_strategy": "weighted_samples",
    "seed": dataset.seed,
    "epoch": epoch,
    "batch_size": dataset.batch_size,
    "batch_idx": next_batch_idx,
}
```

The concatenation fingerprint must include:

- ordered source instances;
- each source fingerprint and resolved revision;
- selected split and file patterns;
- each source's `max_samples` limit;
- schema and audio configuration;
- shuffle strategy and its version.

Restore the checkpoint by validating its fingerprint and configuration, then
calling `set_epoch(state["epoch"])` followed by
`set_batch_idx(state["batch_idx"])`. Resume must fail fast when a supplied
fingerprint differs. Worker and buffer counts are performance configuration
and are intentionally excluded.

## Runtime ownership

`concatenate_datasets()` clones source descriptors without consuming, stopping,
or mutating child pipelines. Dataset workers start lazily at first batch
consumption, so normal concat construction creates only the concatenated worker
pool. The concatenated runtime never consumes batches from a child runtime.

The exact child ownership policy must be explicit in API documentation. A
surprising permanent invalidation of input dataset objects is not acceptable.

## Invariants

For every epoch:

1. Every exposed input row occurs exactly once.
2. No row is emitted before its global scheduled position.
3. Worker timing does not affect output order.
4. Worker and buffer counts do not affect output order.
5. Parquet files are downloaded only through the standard Hugging Face cache.
6. Fully skipped chunks are not downloaded or decoded.
7. Memory remains bounded by configured queues plus documented in-flight worker
   chunks.
8. Only the final global batch may be incomplete.
9. Schema incompatibility fails before runtime work begins.

## Failure behavior

- A missing or corrupt Parquet shard stops the complete concatenated pipeline.
- A decode error reports source ID, file, row group, and row coordinate.
- A source revision mismatch invalidates the concatenation fingerprint.
- Worker errors propagate through the shared result queue.
- Closing the concatenated dataset stops all shared stages without waiting on a
  permanently full queue.
- There is no silent source removal, sample replacement, or retry with another
  dataset.

## Test plan

### Coverage and schema

- Concatenate zero, one, and many sources.
- Reject an empty source list.
- Reject incompatible columns, features, and audio configuration.
- Verify every input row occurs exactly once.
- Verify nested concatenations flatten correctly.
- Include the same source more than once.

### Size variation

- Mix sources with strongly different row counts.
- Mix Parquet files and row groups with strongly different sizes.
- Include sources smaller than one batch.
- Verify batches span source boundaries correctly.
- Verify only the final global batch is partial.

### Determinism

- Repeat the same seed and epoch.
- Verify sample-level source labels match remaining-row probabilities over the
  epoch and exact source counts match source sizes.
- Verify early batches mix sources for representative non-trivial ratios rather
  than emitting complete source chunks.
- Compare `num_workers=1` with several workers.
- Compare different Parquet and batch buffer sizes.
- Verify different epochs produce different schedules.
- Verify stable output across nested and flattened construction.
- Stress delayed early chunks while later chunks finish first.

### Resume

- Skip zero batches.
- Skip at chunk and source boundaries.
- Skip into a deterministically shuffled chunk.
- Resume immediately before and after the final partial batch.
- Skip beyond the complete concatenation.
- Resume with a different worker count.
- Compare every resumed batch with the unbroken sample-level mixed baseline.
- Verify replayed per-source consumed counts seek past fully skipped chunks
  without downloading or decoding them.
- Reject changed fingerprints, source order, strategy, batch size, or revision.

### Performance and memory

- Verify only one shared worker pool exists.
- Verify queue bounds under out-of-order completion.
- Verify fully skipped sources do not download shards.
- Benchmark scheduler construction with many sources and chunks.
- Verify standard Hugging Face cache reuse across duplicate sources.

## Recommended first implementation

The first implementation should include only:

- strict schemas;
- flattened immutable source descriptors;
- lazy `weighted_samples` source selection;
- logical batch-size-one source cursors backed by shared chunk workers;
- per-source decoded-row queues and one deterministic global batch assembler;
- one shared runtime pipeline;
- stable hash-based deterministic scheduling;
- concatenation fingerprints;
- exact `set_epoch()` and `set_batch_idx()` support;
- the existing bounded reorder mechanism.

Optional balancing, schema unions, oversampling, and fine-grained shuffle
windows should remain separate future proposals.

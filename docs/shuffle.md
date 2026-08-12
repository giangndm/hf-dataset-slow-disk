# Deterministic Shuffle and Resume

## Design Philosophy

Shuffle is defined as a reproducible mapping from dataset state to output
order. Storage timing, worker completion order, and buffer sizes are excluded
from that state. Only stable metadata, the shuffle algorithm version, seed,
epoch, and batch position may affect which sample appears next.

For an individual dataset, the algorithm shuffles row-group chunks and then
rows within each chunk, preserving sequential I/O. For concat datasets, a
counter-based random draw and Fenwick tree select one source per sample in
proportion to remaining rows; the selected source contributes its next
locality-preserving row.

Resume reconstructs order rather than serializing worker queues. It translates
`batch_idx` into a logical row position, seeks through cached chunk counts, and
replays concat source labels when required. Skipped prefixes cause no Parquet
download or audio decoding. Workers may finish I/O out of order, but reorder
gates and the deterministic batch assembler prevent timing from changing
output.

The library preserves output order across worker counts, buffer sizes, and
worker completion timing.

## Configuration

Seed configuration belongs only to `shuffle()`:

```python
dataset = load_dataset("capleaf/viVoice", split="train").shuffle(seed=42)
dataset.set_epoch(3)
```

`load_dataset()` and `concatenate_datasets()` do not accept shuffle flags or a
seed. Calling `set_epoch()` resets the next batch index to zero.

## Individual datasets

An individual dataset shuffles physical chunk order and then shuffles rows
within each chunk. ``repeat=N`` expands every logical chunk to ``N`` scheduled
occurrences before this shuffle, so repeated occurrences can receive different
chunk-local row orders. This preserves slow-disk locality; it is not a uniform
sample permutation across the entire dataset.

Every chunk has a deterministic sequence number. Workers may decode chunks out
of order, but the reorder gate releases fragments only in sequence order.

## Concat datasets

Concat adds deterministic sample-level source mixing. At every output position,
the selector chooses a source in proportion to its remaining rows:

```text
draw = stable_uint(seed, epoch, sample_position) mod total_remaining
source = first Fenwick prefix greater than draw
remaining[source] -= 1
```

The chosen source contributes its next row from its own locality-preserving
cursor. Selection is without replacement: every row occurs once, and final
source counts exactly match source sizes. A batch may contain multiple sources,
but no contract forces every batch to contain every source.

## Exact resume

`batch_idx` is the zero-based index of the next batch:

```python
dataset.set_epoch(checkpoint["epoch"])
dataset.set_batch_idx(checkpoint["batch_idx"])
```

Save at least:

```python
checkpoint = {
    "revision": dataset.revision,
    "seed": dataset.seed,
    "epoch": dataset.epoch,
    "batch_idx": dataset.batch_idx,
    "batch_size": dataset.batch_size,
}
```

For individual datasets, resume converts the batch index to a row offset and
seeks through chunk prefix counts. For concat datasets, it replays only the
source-label selector, calculates rows consumed per source, and seeks every
source cursor independently. Replay performs no Parquet download or decoding.

Fully consumed chunks are omitted. If resume lands inside a chunk, rows are
shuffled deterministically before the consumed prefix is removed.

The valid range is:

```text
0 <= batch_idx <= ceil(len(dataset) / batch_size)
```

The upper bound represents an exhausted epoch. Larger or negative values raise
`ValueError`.

## Checkpoint rules

Exact resume requires the same:

- resolved dataset revision and source order;
- selected files, split, and `max_samples`;
- shuffle seed and epoch;
- batch size and library scheduling algorithm.

`num_workers`, `buffer_size`, and `parquet_buffer_size` are performance settings
and may change when resuming.

Count a batch as complete only after the corresponding model and optimizer
update has succeeded. Restore `set_epoch()` before `set_batch_idx()`.

## Determinism contract

For fixed data and configuration:

- repeated runs produce identical batches;
- one worker and multiple workers produce identical batches;
- changing buffer sizes does not change batches;
- changing epoch changes deterministic order;
- nested and flattened concat construction produce identical order;
- skipped prefixes are not downloaded or decoded.

See [slow-disk runtime](slow_disk.md) and [concat design](concat.md).

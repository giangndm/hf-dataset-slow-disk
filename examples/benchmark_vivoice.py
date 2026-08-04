"""Benchmark decoded sample throughput on capleaf/viVoice."""

from __future__ import annotations

import argparse
import time

from hf_dataset_slow_disk import load_dataset


BATCH_SIZE = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1_024, help="Maximum samples to read")
    parser.add_argument("--workers", type=int, default=2, help="Background decode processes")
    parser.add_argument("--buffer-size", type=int, default=8, help="Maximum prefetched batches")
    parser.add_argument("--parquet-buffer-size", type=int, default=2, help="Downloaded-ahead Parquet files")
    parser.add_argument("--training-seconds", type=float, default=1.0, help="Simulated training time per batch")
    parser.add_argument("--log-every", type=int, default=10, help="Print every N batches")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.samples, args.workers, args.buffer_size, args.parquet_buffer_size, args.log_every) <= 0 or args.training_seconds < 0:
        raise ValueError("counts must be positive and --training-seconds must be non-negative")

    print("Loading Parquet metadata for capleaf/viVoice...")
    load_started = time.perf_counter()
    dataset = load_dataset(
        "capleaf/viVoice",
        split="train",
        max_samples=args.samples,
        batch_size=BATCH_SIZE,
        num_workers=args.workers,
        buffer_size=args.buffer_size,
        parquet_buffer_size=args.parquet_buffer_size,
    )
    print(
        f"Ready: samples={len(dataset):,}, chunks={len(dataset.chunks):,}, "
        f"metadata_time={time.perf_counter() - load_started:.2f}s"
    )

    print(
        f"Prefetch: workers={args.workers}, parquet_buffer={args.parquet_buffer_size} files, "
        f"batch_buffer={args.buffer_size} batches, "
        f"batch_size={BATCH_SIZE}, simulated_training={args.training_seconds:.2f}s/batch"
    )
    total_samples = 0
    total_get_time = 0.0

    try:
        batch_index = 0
        while True:
            time.sleep(args.training_seconds)
            get_started = time.perf_counter()
            try:
                batch = dataset.get()
            except StopIteration:
                break
            get_time = time.perf_counter() - get_started

            batch_index += 1
            batch_samples = len(batch[dataset.column_names[0]])
            total_samples += batch_samples
            total_get_time += get_time

            if batch_index % args.log_every == 0 or total_samples == len(dataset):
                get_throughput = total_samples / total_get_time if total_get_time else float("inf")
                print(
                    f"batch={batch_index:,} samples={total_samples:,}/{len(dataset):,} "
                    f"last_get={get_time * 1_000:.2f}ms "
                    f"get_throughput={get_throughput:.2f} samples/s"
                )
    finally:
        dataset.close()

    print(
        f"Result: {total_samples:,} samples, training stalled {total_get_time:.3f}s "
        f"waiting for data ({total_samples / total_get_time:.2f} samples/s while getting)"
    )


if __name__ == "__main__":
    main()

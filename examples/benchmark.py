"""Benchmark ten decoded batches from capleaf/viVoice."""

from __future__ import annotations

import time

from hf_dataset_slow_disk import load_dataset


BATCH_SIZE = 8
NUM_BATCHES = 10
NUM_WORKERS = 2
BUFFER_SIZE = 8
PARQUET_BUFFER_SIZE = 2
TRAINING_SECONDS = 1.0


def main() -> None:
    dataset = load_dataset(
        "capleaf/viVoice",
        split="train",
        max_samples=BATCH_SIZE * NUM_BATCHES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        buffer_size=BUFFER_SIZE,
        parquet_buffer_size=PARQUET_BUFFER_SIZE,
        decode_audio=True,
    )
    total_samples = 0
    total_get_time = 0.0
    get_started = time.perf_counter()

    try:
        for batch_idx, batch in enumerate(dataset):
            get_time = time.perf_counter() - get_started

            total_samples += len(batch[dataset.column_names[0]])
            total_get_time += get_time
            throughput = total_samples / total_get_time if total_get_time else float("inf")
            print(
                f"batch={batch_idx + 1}/{NUM_BATCHES} "
                f"samples={total_samples} "
                f"last_get={get_time * 1_000:.2f}ms "
                f"get_throughput={throughput:.2f} samples/s"
            )
            if batch_idx + 1 >= NUM_BATCHES:
                break

            # Simulate model work while background workers refill the buffer.
            time.sleep(TRAINING_SECONDS)
            get_started = time.perf_counter()
    finally:
        dataset.close()


if __name__ == "__main__":
    main()

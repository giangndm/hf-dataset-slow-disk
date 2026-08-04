"""Smallest Hub example: download/read one Parquet row group at a time."""

from hf_dataset_slow_disk import load_dataset


def main() -> None:
    dataset = load_dataset(
        "hf-internal-testing/librispeech_asr_dummy",
        split="validation",
        data_files="**/*.parquet",
    ).shuffle(seed=42)
    try:
        for batch_idx, batch in enumerate(dataset):
            print(f"batch={batch_idx}: {batch}")
            break
        print(f"rows={len(dataset)}, chunks={len(dataset.chunks)}")
    finally:
        dataset.close()


if __name__ == "__main__":
    main()

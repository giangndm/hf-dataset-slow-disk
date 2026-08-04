"""Smallest local Parquet example."""

from hf_dataset_slow_disk import load_dataset

def main() -> None:
    dataset = load_dataset("parquet", data_files="samples.parquet", split="train", decode_audio=False)
    try:
        print(dataset.get())
    finally:
        dataset.close()


if __name__ == "__main__":
    main()

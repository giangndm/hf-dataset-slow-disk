"""Print ten batches concatenated from viVoice and HeySQuAD."""

from __future__ import annotations

from typing import Any

from hf_dataset_slow_disk import concatenate_datasets, load_dataset


BATCH_SIZE = 8
NUM_BATCHES = 10
SEED = 42


def normalize_vivoice(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a viVoice row from ``text`` to the shared speech schema."""
    return {
        "audio": row["audio"],
        "transcription": row["text"],
        "source": "capleaf/viVoice",
    }


def normalize_heysquad(row: dict[str, Any]) -> dict[str, Any]:
    """Project a HeySQuAD row onto the shared speech schema."""
    return {
        "audio": row["audio"],
        "transcription": row["transcription"],
        "source": "fixie-ai/HeySQuAD_human",
    }


def main() -> None:
    vivoice = load_dataset(
        "capleaf/viVoice",
        split="train",
        decode_audio=True,
    )
    heysquad = load_dataset(
        "fixie-ai/HeySQuAD_human",
        split="train",
        decode_audio=True,
    )
    dataset = concatenate_datasets(
        [vivoice, heysquad],
        transform_fns=[normalize_vivoice, normalize_heysquad],
        column_names=["audio", "transcription", "source"],
        batch_size=BATCH_SIZE,
    ).shuffle(seed=SEED)

    try:
        for batch_idx, batch in enumerate(dataset):
            print(f"\nbatch={batch_idx + 1}/{NUM_BATCHES} size={len(batch['transcription'])}")
            for sample_idx, (source, transcription) in enumerate(
                zip(batch["source"], batch["transcription"], strict=True)
            ):
                print(f"  [{sample_idx}] {source}: {transcription}")
            if batch_idx + 1 >= NUM_BATCHES:
                break
    finally:
        dataset.close()
        vivoice.close()
        heysquad.close()


if __name__ == "__main__":
    main()

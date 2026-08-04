"""Public Hugging Face-like dataset interface."""

from .dataset import Audio, ChunkedDataset, Dataset, DatasetDict, ParquetChunk, load_dataset

__all__ = [
    "Audio",
    "ChunkedDataset",
    "Dataset",
    "DatasetDict",
    "ParquetChunk",
    "load_dataset",
]

__version__ = "0.1.0"

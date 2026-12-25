import os
from pathlib import Path
from typing import Protocol

import numpy as np
from fastembed import TextEmbedding

from voice_agent.config import Settings


class Embedder(Protocol):
    """Returns unit vectors, so a dot product is the cosine similarity."""

    def embed_query(self, text: str) -> np.ndarray: ...

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedder:
    def __init__(self, model_name: str, threads: int = 2) -> None:
        # The library's default is the temporary folder, which some systems empty on reboot.
        cache = os.getenv("FASTEMBED_CACHE_PATH") or str(Path.home() / ".cache" / "fastembed")
        self._model = TextEmbedding(model_name, cache_dir=cache, threads=threads)

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(next(iter(self._model.query_embed(text))))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        # Batches of similar length waste less time on padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        embeddings = np.stack(list(self._model.embed([texts[i] for i in order], batch_size=16)))
        vectors = np.empty_like(embeddings)
        vectors[order] = embeddings
        return _normalize(vectors)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


if __name__ == "__main__":
    # Download the model ahead of time, for example while building an image.
    FastEmbedder(Settings().embedding_model)

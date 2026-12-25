import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from voice_agent.retrieval.chunks import Chunk


def embedding_text(chunk: Chunk) -> str:
    return f"{chunk.title}. {chunk.text}"


def save_index(path: Path, chunks: Sequence[Chunk], vectors: np.ndarray, model_name: str) -> None:
    np.savez_compressed(
        path, vectors=vectors.astype(np.float16), fingerprint=_fingerprint(chunks, model_name)
    )


def load_index(path: Path, chunks: Sequence[Chunk], model_name: str) -> np.ndarray:
    with np.load(path) as index:
        if index["fingerprint"] != _fingerprint(chunks, model_name):
            raise ValueError(
                f"{path} was built from other articles or another embedding model. "
                "Run: uv run python -m scripts.build_kb"
            )
        return index["vectors"].astype(np.float32)


def _fingerprint(chunks: Sequence[Chunk], model_name: str) -> str:
    content = "\0".join([model_name, *map(embedding_text, chunks)])
    return hashlib.sha256(content.encode()).hexdigest()

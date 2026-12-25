import numpy as np
import pytest

from voice_agent.retrieval import embedding
from voice_agent.retrieval.embedding import FastEmbedder


class LengthModel:
    """Embeds a text as (length, 1), so every vector can be traced back to its text."""

    def __init__(self, model_name, cache_dir, threads):
        pass

    def embed(self, texts, batch_size):
        return (np.array([len(text), 1.0]) for text in texts)

    def query_embed(self, text):
        return self.embed([text], batch_size=1)


@pytest.fixture
def embedder(monkeypatch):
    monkeypatch.setattr(embedding, "TextEmbedding", LengthModel)
    return FastEmbedder("any-model")


def test_documents_keep_their_order(embedder):
    vectors = embedder.embed_documents(["aaaa", "a", "aa"])

    np.testing.assert_allclose(vectors[:, 0] / vectors[:, 1], [4, 1, 2])


def test_vectors_have_unit_length(embedder):
    vectors = [embedder.embed_query("aaa"), *embedder.embed_documents(["a", "aaaa"])]

    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)

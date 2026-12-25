import numpy as np

from voice_agent.config import Settings
from voice_agent.retrieval import embedding
from voice_agent.retrieval.loading import load_retriever


def test_shipped_index_matches_the_shipped_articles(monkeypatch):
    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def query_embed(self, text):
            yield np.ones(384)

    monkeypatch.setattr(embedding, "TextEmbedding", Model)
    settings = Settings()

    retriever = load_retriever(settings.kb_dir, settings.embedding_model)

    assert len(retriever.search("How do I renew my domain?")) == 3

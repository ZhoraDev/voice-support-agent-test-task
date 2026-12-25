from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from voice_agent.retrieval.chunks import load_articles, split_articles
from voice_agent.retrieval.embedding import FastEmbedder
from voice_agent.retrieval.index import fingerprint, load_index
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.retrieval.vectors import ArrayStore, QdrantStore


def load_retriever(kb_dir: Path, model_name: str, qdrant_url: str = "") -> HybridRetriever:
    """Load the articles and their vectors, which go to Qdrant if its address is given."""
    articles = load_articles(kb_dir / "articles.jsonl")
    chunks = split_articles(articles)
    vectors = load_index(kb_dir / "index.npz", chunks, model_name)
    if not qdrant_url:
        store = ArrayStore(articles, chunks, vectors)
    else:
        # A cold database takes seconds to create a collection. During a call the workflow stops
        # waiting much earlier.
        client = QdrantClient(url=qdrant_url, timeout=30, check_compatibility=False)
        # Other articles or another model go to another collection, never into a mix of both.
        collection = f"articles-{fingerprint(chunks, model_name)[:12]}"
        try:
            store = QdrantStore(client, collection, articles, chunks, vectors)
        except ResponseHandlingException as error:
            raise ConnectionError(
                f"Qdrant does not answer at {qdrant_url}. Start it, or unset QDRANT_URL "
                "to keep the vectors in memory."
            ) from error
    return HybridRetriever(articles, store, FastEmbedder(model_name))

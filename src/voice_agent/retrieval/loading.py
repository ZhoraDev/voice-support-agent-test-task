from pathlib import Path

from voice_agent.retrieval.chunks import load_articles, split_articles
from voice_agent.retrieval.embedding import FastEmbedder
from voice_agent.retrieval.index import load_index
from voice_agent.retrieval.search import HybridRetriever


def load_retriever(kb_dir: Path, model_name: str) -> HybridRetriever:
    articles = load_articles(kb_dir / "articles.jsonl")
    chunks = split_articles(articles)
    vectors = load_index(kb_dir / "index.npz", chunks, model_name)
    return HybridRetriever(articles, chunks, vectors, FastEmbedder(model_name))

"""Compare search variants on real questions. Runs locally, without LiveKit credits.

uv run python -m eval.retrieval
"""

import sys
import time

import numpy as np

from eval.questions import Question, load_questions
from voice_agent.config import Settings
from voice_agent.retrieval.chunks import load_articles, split_articles
from voice_agent.retrieval.embedding import FastEmbedder
from voice_agent.retrieval.index import load_index
from voice_agent.retrieval.search import HybridRetriever

MIN_HIT_AT_3 = 0.75

VARIANTS = {
    "semantic only": {"dense_weight": 1.0, "lexical_weight": 0.0},
    "bm25 only": {"dense_weight": 0.0, "lexical_weight": 1.0},
    "hybrid 1:1": {"dense_weight": 1.0, "lexical_weight": 1.0},
    "hybrid 1:0.15": {"dense_weight": 1.0, "lexical_weight": 0.15},
}


def evaluate(retriever: HybridRetriever, questions: list[Question]) -> tuple[float, float, float]:
    first, top3, seconds = [], [], []
    for item in questions:
        started = time.perf_counter()
        found = [hit.article_id for hit in retriever.search(item.question)]
        seconds.append(time.perf_counter() - started)
        first.append(found[0] in item.article_ids)
        top3.append(not set(found).isdisjoint(item.article_ids))
    return float(np.mean(first)), float(np.mean(top3)), float(np.median(seconds))


def main() -> int:
    settings = Settings()
    articles = load_articles(settings.kb_dir / "articles.jsonl")
    chunks = split_articles(articles)
    vectors = load_index(settings.kb_dir / "index.npz", chunks, settings.embedding_model)
    embedder = FastEmbedder(settings.embedding_model)

    worst = 1.0
    print(f"{'variant':16}{'questions':16}{'n':>4}{'hit@1':>8}{'hit@3':>8}{'p50 ms':>8}")
    for name, weights in VARIANTS.items():
        retriever = HybridRetriever(articles, chunks, vectors, embedder, **weights)
        for kind in ("human", "synthetic"):
            questions = load_questions(kind)
            hit1, hit3, p50 = evaluate(retriever, questions)
            print(f"{name:16}{kind:16}{len(questions):4}{hit1:8.0%}{hit3:8.0%}{p50 * 1000:8.0f}")
            if name == "hybrid 1:0.15":
                worst = min(worst, hit3)
    return int(worst < MIN_HIT_AT_3)


if __name__ == "__main__":
    sys.exit(main())

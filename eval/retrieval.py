"""Compare search variants on real questions. Runs locally, without LiveKit credits.

uv run python -m eval.retrieval

With QDRANT_URL set, the variant in use also runs against that database.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from eval.questions import load_questions
from voice_agent.config import Settings
from voice_agent.retrieval.chunks import load_articles, split_articles
from voice_agent.retrieval.embedding import FastEmbedder
from voice_agent.retrieval.index import load_index
from voice_agent.retrieval.loading import load_retriever
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.retrieval.vectors import ArrayStore

MIN_HIT_AT_3 = 0.80

WEIGHTS = {
    "semantic only": {"dense_weight": 1.0, "lexical_weight": 0.0},
    "bm25 only": {"dense_weight": 0.0, "lexical_weight": 1.0},
    "hybrid 1:1": {"dense_weight": 1.0, "lexical_weight": 1.0},
    "hybrid 1:0.15 (used)": {"dense_weight": 1.0, "lexical_weight": 0.15},
}

# question, rewritten question, ids of the right articles
Case = tuple[str, str | None, set[str]]


def load_cases(titles: dict[str, str]) -> dict[str, list[Case]]:
    folder = Path(__file__).parent
    # Titles written by the agent's own model, saved so that this check is free to repeat.
    rewrites = json.loads((folder / "rewrites.json").read_text(encoding="utf-8"))
    follow_ups = yaml.safe_load((folder / "follow_ups.yaml").read_text(encoding="utf-8"))
    human = [(q.question, set(q.article_ids)) for q in load_questions("human")]
    synthetic = [(q.question, set(q.article_ids)) for q in load_questions("synthetic")]
    turns = [(turn["question"], turn, {titles[turn["article"]]}) for turn in follow_ups]
    return {
        "human": [(text, None, ids) for text, ids in human],
        "human, rewritten": [(text, rewrites[text], ids) for text, ids in human],
        "synthetic": [(text, None, ids) for text, ids in synthetic],
        "follow-up": [(text, None, ids) for text, _, ids in turns],
        "follow-up, joined": [
            (text, f"{turn['history'][0].removeprefix('Customer: ')} {text}", ids)
            for text, turn, ids in turns
        ],
        "follow-up, rewritten": [(text, rewrites[text], ids) for text, _, ids in turns],
    }


def evaluate(retriever: HybridRetriever, cases: list[Case]) -> tuple[float, float, float]:
    first, top3, seconds = [], [], []
    for question, rewritten, article_ids in cases:
        started = time.perf_counter()
        found = [hit.article_id for hit in retriever.search(question, rewritten)]
        seconds.append(time.perf_counter() - started)
        first.append(found[0] in article_ids)
        top3.append(not article_ids.isdisjoint(found))
    return float(np.mean(first)), float(np.mean(top3)), float(np.median(seconds))


def main() -> int:
    settings = Settings.from_env()
    articles = load_articles(settings.kb_dir / "articles.jsonl")
    chunks = split_articles(articles)
    vectors = load_index(settings.kb_dir / "index.npz", chunks, settings.embedding_model)
    embedder = FastEmbedder(settings.embedding_model)
    cases = load_cases({article.title: article.id for article in articles})

    print(f"{'search':22}{'questions':22}{'n':>4}{'hit@1':>8}{'hit@3':>8}{'p50 ms':>8}")
    store = ArrayStore(articles, chunks, vectors)
    retrievers = {
        name: HybridRetriever(articles, store, embedder, **weights)
        for name, weights in WEIGHTS.items()
    }
    if settings.qdrant_url:
        retrievers["used, in Qdrant"] = load_retriever(
            settings.kb_dir, settings.embedding_model, settings.qdrant_url
        )
    hit3 = 0.0
    for name, retriever in retrievers.items():
        for kind, items in cases.items():
            hit1, hit3_of_kind, p50 = evaluate(retriever, items)
            if kind == "human, rewritten":
                hit3 = hit3_of_kind
            print(f"{name:22}{kind:22}{len(items):4}{hit1:8.0%}{hit3_of_kind:8.0%}{p50 * 1e3:8.0f}")
    return int(hit3 < MIN_HIT_AT_3)


if __name__ == "__main__":
    sys.exit(main())

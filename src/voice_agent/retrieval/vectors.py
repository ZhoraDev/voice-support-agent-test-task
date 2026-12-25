"""Where article vectors live: in memory, or in a Qdrant database."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient, models

from voice_agent.retrieval.chunks import Article, Chunk


class VectorStore(Protocol):
    def article_scores(self, queries: Sequence[np.ndarray]) -> list[np.ndarray]:
        """For every query, how close each article comes: the similarity of its best chunk."""


class ArrayStore:
    """Compares a query with every vector, which is instant for a few thousand of them."""

    def __init__(
        self, articles: Sequence[Article], chunks: Sequence[Chunk], vectors: np.ndarray
    ) -> None:
        self._article_count = len(articles)
        self._article_of = _article_positions(articles, chunks)
        self._vectors = vectors

    def article_scores(self, queries: Sequence[np.ndarray]) -> list[np.ndarray]:
        return [
            _best_per_article(
                self._vectors @ query, self._article_of, np.full(self._article_count, -1.0)
            )
            for query in queries
        ]


class QdrantStore:
    """Asks Qdrant for the closest chunks. The first start fills the collection."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        articles: Sequence[Article],
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        candidates: int = 100,
    ) -> None:
        self._client = client
        self._collection = collection
        self._candidates = candidates
        self._article_count = len(articles)
        self._article_of = _article_positions(articles, chunks)
        self._fill(chunks, vectors)

    def article_scores(self, queries: Sequence[np.ndarray]) -> list[np.ndarray]:
        answers = self._client.query_batch_points(
            self._collection,
            [
                models.QueryRequest(query=query.tolist(), limit=self._candidates)
                for query in queries
            ],
        )
        return [self._scores(answer.points) for answer in answers]

    def _scores(self, points: Sequence[models.ScoredPoint]) -> np.ndarray:
        similarity = np.array([point.score for point in points])
        # The rest are at most as close as the last candidate.
        scores = np.full(self._article_count, similarity.min())
        return _best_per_article(
            similarity, self._article_of[[point.id for point in points]], scores
        )

    def _fill(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(
                    size=vectors.shape[1], distance=models.Distance.COSINE
                ),
            )
        if self._client.count(self._collection).count < len(chunks):
            self._client.upsert(
                self._collection,
                models.Batch(
                    ids=list(range(len(chunks))),
                    vectors=vectors.tolist(),
                    payloads=[
                        {"article_id": chunk.article_id, "title": chunk.title, "text": chunk.text}
                        for chunk in chunks
                    ],
                ),
            )


def _article_positions(articles: Sequence[Article], chunks: Sequence[Chunk]) -> np.ndarray:
    position = {article.id: i for i, article in enumerate(articles)}
    return np.array([position[chunk.article_id] for chunk in chunks])


def _best_per_article(
    similarity: np.ndarray, article_of: np.ndarray, scores: np.ndarray
) -> np.ndarray:
    np.maximum.at(scores, article_of, similarity)
    return scores

from collections.abc import Sequence
from dataclasses import dataclass

import bm25s
import numpy as np
import Stemmer

from voice_agent.retrieval.chunks import Article, Chunk
from voice_agent.retrieval.embedding import Embedder

MAX_ARTICLE_CHARS = 9000


@dataclass(frozen=True)
class Hit:
    article_id: str
    title: str
    url: str
    text: str


class HybridRetriever:
    """Finds articles by meaning, with exact terms as a tie-breaker, and returns them whole."""

    def __init__(
        self,
        articles: Sequence[Article],
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        embedder: Embedder,
        *,
        dense_weight: float = 1.0,
        lexical_weight: float = 0.15,
    ) -> None:
        self._articles = articles
        self._vectors = vectors
        self._embedder = embedder
        self._dense_weight = dense_weight
        self._lexical_weight = lexical_weight
        position = {article.id: i for i, article in enumerate(articles)}
        self._chunk_article = np.array([position[chunk.article_id] for chunk in chunks])
        self._stemmer = Stemmer.Stemmer("english")
        self._bm25 = bm25s.BM25()
        # Titles are repeated to weigh more than the body.
        titled = [f"{f'{article.title}. ' * 3}{article.text}" for article in articles]
        self._bm25.index(self._tokenize(titled), show_progress=False)

    def search(self, question: str, rewritten: str | None = None, k: int = 3) -> list[Hit]:
        """Rank by the question and by its rewritten form, a guess at the article title."""
        dense = self._dense_scores(question)
        if rewritten:
            dense = dense + self._dense_scores(rewritten)
        lexical = self._lexical_scores(rewritten or question)
        scores = self._dense_weight * _zscore(dense) + self._lexical_weight * _zscore(lexical)
        return [self._hit(self._articles[i]) for i in np.argsort(-scores)[:k]]

    def _dense_scores(self, text: str) -> np.ndarray:
        similarity = self._vectors @ self._embedder.embed_query(text)
        best = np.full(len(self._articles), -1.0)
        np.maximum.at(best, self._chunk_article, similarity)
        return best

    def _lexical_scores(self, text: str) -> np.ndarray:
        [tokens] = self._tokenize([text])
        # "No." and "Is it?" consist of stop words only, and bm25s fails on an empty query.
        return self._bm25.get_scores(tokens) if tokens else np.zeros(len(self._articles))

    def _tokenize(self, texts: list[str]) -> list[list[str]]:
        return bm25s.tokenize(
            texts, stopwords="en", stemmer=self._stemmer, return_ids=False, show_progress=False
        )

    @staticmethod
    def _hit(article: Article) -> Hit:
        text = article.text
        if len(text) > MAX_ARTICLE_CHARS:
            text = text[:MAX_ARTICLE_CHARS].rpartition("\n")[0]
        return Hit(article.id, article.title, article.url, text)


def _zscore(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + 1e-6)

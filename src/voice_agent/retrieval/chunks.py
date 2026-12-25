import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_LAYOUT_MARKER = re.compile(r"^\s*(?:##|-|\d+\.) ", re.MULTILINE)


@dataclass(frozen=True)
class Article:
    id: str
    url: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    article_id: str
    title: str
    text: str


def load_articles(path: Path) -> list[Article]:
    lines = path.read_text(encoding="utf-8").splitlines()
    articles = [Article(**json.loads(line)) for line in lines if line.strip()]
    if not articles:
        raise ValueError(f"no articles in {path}")
    return articles


def split_articles(articles: Iterable[Article], size: int = 150, overlap: int = 30) -> list[Chunk]:
    """Split into word windows: each starts `size` words after the last and adds `overlap` more."""
    chunks = []
    for article in articles:
        words = _LAYOUT_MARKER.sub("", article.text).split()
        last_start = max(len(words) - overlap, 1)
        for start in range(0, last_start, size):
            text = " ".join(words[start : start + size + overlap])
            chunks.append(Chunk(article.id, article.title, text))
    return chunks

"""Build the knowledge base and its search index from the WixQA help center corpus."""

import json
import os
import re
from dataclasses import asdict
from html.parser import HTMLParser
from pathlib import Path

from huggingface_hub import hf_hub_download

from voice_agent.config import Settings
from voice_agent.retrieval.chunks import Article, split_articles
from voice_agent.retrieval.embedding import FastEmbedder
from voice_agent.retrieval.index import embedding_text, save_index

DATASET = "Wix/WixQA"
REVISION = "d662dc42479c14e202eccd832f8c4b66a035c4cc"

_IN_SCOPE = re.compile(
    r"\b(premium|studio plan|site plan|domains?|dns|name ?servers?|refunds?|billing|invoices?"
    r"|subscriptions?|renew\w*|auto-renew\w*|payment method|vouchers?|business email"
    r"|google workspace|mailbox\w*|cancel\w*|upgrad\w*|downgrad\w*)\b",
    re.IGNORECASE,
)
# Features a site owner uses to sell to their own customers, not what they pay Wix for.
_OUT_OF_SCOPE = re.compile(
    r"wix (stores|bookings|events|restaurants|hotels|video|blog|contacts|groups|invoices)"
    r"|\bpos\b|price quotes|invoice generator|creating and managing (recurring )?invoices"
    r"|pricing plans|dropship|online program|refunding|customer|order|ticket|visitors|\bads?\b"
    r"|as a payment method|payment method in wix photo|on your checkout|mailing list"
    r"|connecting a payment method|wix payments account|analytics",
    re.IGNORECASE,
)

_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200e\u200f\ufeff"))

_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCKS = _HEADINGS | {"p", "div", "br", "tr"}
_LISTS = {"ul", "ol"}
_HIDDEN = {"script", "style"}


class _ArticleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._counters: list[int | None] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _HIDDEN:
            self._hidden += 1
        elif tag in _LISTS:
            self._counters.append(0 if tag == "ol" else None)
        elif tag == "li":
            self.parts.append("\n" + self._bullet())
        elif tag in _BLOCKS:
            self.parts.append("\n## " if tag in _HEADINGS else "\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _HIDDEN:
            self._hidden -= 1
        elif tag in _LISTS and self._counters:
            self._counters.pop()
            self.parts.append("\n")
        elif tag in _BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.parts.append(re.sub(r"\s+", " ", data))

    def _bullet(self) -> str:
        indent = "  " * (len(self._counters) - 1)
        if not self._counters or self._counters[-1] is None:
            return f"{indent}- "
        self._counters[-1] += 1
        return f"{indent}{self._counters[-1]}. "


def html_to_text(html: str) -> str:
    """Keep the structure a reader sees: `## ` headings, numbered steps and nested bullets."""
    parser = _ArticleParser()
    parser.feed(html)
    text = "".join(parser.parts).translate(_INVISIBLE)
    text = re.sub(r"(?<=\S)[ \t]+", " ", text)
    text = re.sub(r"(\n[ ]*(?:##|-|\d+\.) )\s*\n\s*", r"\1", text)
    text = re.sub(r"^ +(?! *(?:-|\d+\.) )", "", text, flags=re.MULTILINE)
    lines = (line.rstrip() for line in text.splitlines())
    return "\n".join(line for line in lines if line.strip(" #-|"))


def in_scope(title: str) -> bool:
    return bool(_IN_SCOPE.search(title)) and not _OUT_OF_SCOPE.search(title)


def fetch(filename: str) -> list[dict]:
    path = hf_hub_download(DATASET, filename, repo_type="dataset", revision=REVISION)
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def select_articles(rows: list[dict]) -> list[Article]:
    return [
        Article(row["id"], row["url"], row["title"], html_to_text(row["html_content"]))
        for row in sorted(rows, key=lambda row: row["title"])
        if row["article_type"] == "article" and in_scope(row["title"])
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    settings = Settings()
    articles = select_articles(fetch("wix_kb_corpus/wix_kb_corpus.jsonl"))
    write_jsonl(settings.kb_dir / "articles.jsonl", [asdict(article) for article in articles])

    chunks = split_articles(articles)
    print(f"{len(articles)} articles, {len(chunks)} chunks; embedding takes a few minutes")
    embedder = FastEmbedder(settings.embedding_model, threads=os.cpu_count() or 2)
    vectors = embedder.embed_documents([embedding_text(chunk) for chunk in chunks])
    save_index(settings.kb_dir / "index.npz", chunks, vectors, settings.embedding_model)


if __name__ == "__main__":
    main()

import json

import pytest

from voice_agent.retrieval.chunks import Article, load_articles, split_articles


def article(text: str) -> Article:
    return Article(id="a", url="https://example.com/a", title="Title", text=text)


def test_chunks_overlap_and_keep_every_word():
    words = [f"w{i}" for i in range(400)]

    chunks = split_articles([article(" ".join(words))], size=150, overlap=30)

    assert len(chunks) == 3
    assert set(" ".join(chunk.text for chunk in chunks).split()) == set(words)
    assert chunks[0].text.split()[-30:] == chunks[1].text.split()[:30]


def test_layout_markers_are_not_searchable_text():
    [chunk] = split_articles([article("## Steps\n1. Open Domains\n  - Click Edit")])

    assert chunk.text == "Steps Open Domains Click Edit"


def test_short_tail_does_not_become_a_duplicate_chunk():
    words = [f"w{i}" for i in range(170)]

    assert len(split_articles([article(" ".join(words))], size=150, overlap=30)) == 1


def test_articles_are_loaded_in_file_order(tmp_path):
    rows = [{"id": i, "url": f"https://example.com/{i}", "title": i, "text": "body"} for i in "ba"]
    path = tmp_path / "articles.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    assert [a.id for a in load_articles(path)] == ["b", "a"]


def test_empty_knowledge_base_is_an_error(tmp_path):
    path = tmp_path / "articles.jsonl"
    path.write_text("")

    with pytest.raises(ValueError, match="no articles"):
        load_articles(path)

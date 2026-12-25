import numpy as np
import pytest

from tests.fakes import KeywordEmbedder
from voice_agent.retrieval.chunks import Article, split_articles
from voice_agent.retrieval.index import load_index, save_index
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.retrieval.vectors import ArrayStore


def article(id: str, title: str, text: str) -> Article:
    return Article(id=id, url=f"https://example.com/{id}", title=title, text=text)


ARTICLES = [
    article("domain-refund", "Refund Policy for Wix Domains", "Domain purchases are final."),
    article(
        "premium-refund",
        "Requesting a Refund for a Premium Plan",
        "New Premium plans have a refund within 14 days.\n## Steps\n1. Open billing.\n"
        + "2. Cancel the plan."
        + " Extra detail." * 150,
    ),
    article("mx-records", "Adding MX Records", "Add an MX record on the DNS page of your domain."),
    article("invoices", "Downloading Invoices", "Open billing history to download an invoice."),
]
CHUNKS = split_articles(ARTICLES)


@pytest.fixture
def embedder():
    return KeywordEmbedder("refund", "domain", "premium", "mx", "invoice", "cancel")


@pytest.fixture
def retriever(embedder):
    vectors = embedder.embed_documents([f"{chunk.title}. {chunk.text}" for chunk in CHUNKS])
    return HybridRetriever(ARTICLES, ArrayStore(ARTICLES, CHUNKS, vectors), embedder)


def ids(hits):
    return [hit.article_id for hit in hits]


def test_similar_articles_are_told_apart(retriever):
    assert ids(retriever.search("refund for my domain"))[0] == "domain-refund"
    assert ids(retriever.search("refund for my premium plan"))[0] == "premium-refund"


def test_rewritten_query_finds_what_the_question_does_not_say(retriever):
    hits = retriever.search("and for that one?", "Requesting a Refund for a Premium Plan")

    assert ids(hits)[0] == "premium-refund"


@pytest.mark.parametrize("question", ["No.", "And?", "Is it?", "I, I"])
def test_question_without_a_single_searchable_word_still_works(retriever, question):
    assert len(retriever.search(question)) == 3


def test_wrong_rewrite_does_not_hide_the_question(retriever):
    hits = retriever.search("How do I add an MX record?", "Requesting a Refund for a Premium Plan")

    assert "mx-records" in ids(hits)


def test_exact_term_breaks_a_semantic_tie():
    indifferent = KeywordEmbedder()
    vectors = indifferent.embed_documents([chunk.text for chunk in CHUNKS])
    retriever = HybridRetriever(ARTICLES, ArrayStore(ARTICLES, CHUNKS, vectors), indifferent)

    assert ids(retriever.search("Where is the DNS page?"))[0] == "mx-records"


def test_an_article_with_many_matching_chunks_appears_once(retriever):
    hits = retriever.search("refund", "refund")

    assert len(CHUNKS) > len(ARTICLES)
    assert len(ids(hits)) == len(set(ids(hits))) == 3


def test_hit_carries_the_whole_article_with_its_layout(retriever):
    [hit] = retriever.search("premium refund", k=1)

    assert "within 14 days" in hit.text
    assert "\n1. Open billing.\n2. Cancel the plan." in hit.text


def test_very_long_article_is_cut_at_a_line_break(embedder):
    long = article("long", "Refund", "\n".join(f"line {i}" for i in range(3000)))
    chunks = split_articles([long])
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])

    [hit] = HybridRetriever([long], ArrayStore([long], chunks, vectors), embedder).search("refund")

    assert len(hit.text) <= 9000
    assert hit.text.splitlines()[-1] in long.text.splitlines()


def test_index_round_trip(tmp_path):
    vectors = np.eye(len(CHUNKS), dtype=np.float32)
    save_index(tmp_path / "index.npz", CHUNKS, vectors, "model-a")

    np.testing.assert_array_equal(load_index(tmp_path / "index.npz", CHUNKS, "model-a"), vectors)


@pytest.mark.parametrize(("chunks", "model"), [(CHUNKS[:-1], "model-a"), (CHUNKS, "model-b")])
def test_stale_index_is_rejected(tmp_path, chunks, model):
    save_index(tmp_path / "index.npz", CHUNKS, np.eye(len(CHUNKS)), "model-a")

    with pytest.raises(ValueError, match=r"scripts\.build_kb"):
        load_index(tmp_path / "index.npz", chunks, model)

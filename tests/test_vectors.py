import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from qdrant_client import QdrantClient

from tests.fakes import KeywordEmbedder
from tests.test_search import ARTICLES, CHUNKS
from voice_agent.config import Settings
from voice_agent.retrieval.loading import load_retriever
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.retrieval.vectors import ArrayStore, QdrantStore

EMBEDDER = KeywordEmbedder("refund", "domain", "premium", "mx", "invoice", "cancel")
VECTORS = EMBEDDER.embed_documents([f"{chunk.title}. {chunk.text}" for chunk in CHUNKS])


@pytest.fixture
def client():
    return QdrantClient(":memory:")


def qdrant_store(client, **options) -> QdrantStore:
    return QdrantStore(client, "articles", ARTICLES, CHUNKS, VECTORS, **options)


@pytest.mark.parametrize(
    ("question", "rewritten"),
    [
        ("refund for my domain", None),
        ("and for that one?", "Requesting a Refund for a Premium Plan"),
        ("How do I add an MX record?", "Adding MX Records"),
    ],
)
def test_database_finds_the_same_articles_as_the_array(client, question, rewritten):
    in_memory, in_database = (
        HybridRetriever(ARTICLES, store, EMBEDDER)
        for store in (ArrayStore(ARTICLES, CHUNKS, VECTORS), qdrant_store(client))
    )

    assert in_database.search(question, rewritten) == in_memory.search(question, rewritten)


def test_article_beyond_the_candidates_never_outranks_a_found_one(client):
    [scores] = qdrant_store(client, candidates=2).article_scores([EMBEDDER.embed_query("mx")])

    assert ARTICLES[int(np.argmax(scores))].id == "mx-records"
    assert len(scores) == len(ARTICLES)
    assert np.isfinite(scores).all()


def test_second_start_reuses_the_stored_vectors(client, monkeypatch):
    qdrant_store(client)
    monkeypatch.setattr(client, "upsert", lambda *_, **__: pytest.fail("uploaded again"))

    qdrant_store(client)

    assert client.count("articles").count == len(CHUNKS)


def test_interrupted_upload_is_completed(client):
    qdrant_store(client)
    client.delete("articles", points_selector=[0])

    qdrant_store(client)

    assert client.count("articles").count == len(CHUNKS)


def test_unreachable_database_is_explained():
    settings = Settings()

    with pytest.raises(ConnectionError, match="unset QDRANT_URL"):
        load_retriever(settings.kb_dir, settings.embedding_model, "http://127.0.0.1:9")


def test_database_that_is_slow_to_start_is_waited_for():
    class ColdQdrant(BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(2.5)
            self.answer({"exists": True})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.answer({"count": 10_000})

        def answer(self, result):
            body = json.dumps({"result": result, "status": "ok", "time": 0}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    settings = Settings()
    with HTTPServer(("127.0.0.1", 0), ColdQdrant) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            load_retriever(
                settings.kb_dir,
                settings.embedding_model,
                f"http://127.0.0.1:{server.server_port}",
            )
        finally:
            server.shutdown()

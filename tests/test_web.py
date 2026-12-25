import time

import jwt
import pytest
from aiohttp.test_utils import TestClient, TestServer

from voice_agent.config import AGENT_NAME
from voice_agent.web import create_app

SECRET = "secret-that-must-stay-on-the-server"


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("LIVEKIT_URL", "wss://demo.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", SECRET)


@pytest.fixture
async def client(env):
    async with TestClient(TestServer(create_app())) as client:
        yield client


async def issue(client) -> tuple[str, dict]:
    body = await (await client.post("/token")).json()
    return body["url"], jwt.decode(body["token"], SECRET, algorithms=["HS256"])


async def test_token_opens_one_new_room_with_the_agent(client):
    url, first = await issue(client)
    _, second = await issue(client)

    assert url == "wss://demo.livekit.cloud"
    assert first["video"]["roomJoin"] is True
    assert first["video"]["room"] != second["video"]["room"]
    assert first["roomConfig"]["agents"] == [{"agentName": AGENT_NAME}]


async def test_token_is_short_lived_and_allows_only_a_microphone(client):
    _, claims = await issue(client)

    assert claims["exp"] - time.time() <= 600
    assert claims["video"]["canPublishSources"] == ["microphone"]


async def test_page_is_served_without_the_secret(client):
    for path in ("/", "/static/app.js", "/static/wave.js", "/static/style.css"):
        response = await client.get(path)

        assert response.status == 200
        assert SECRET not in await response.text()


def test_missing_credentials_stop_the_server(env, monkeypatch):
    monkeypatch.delenv("LIVEKIT_API_SECRET")

    with pytest.raises(SystemExit, match="LIVEKIT_API_SECRET"):
        create_app()

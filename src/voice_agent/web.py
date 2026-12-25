"""Local web chat for the agent: uv run python -m voice_agent.web"""

import os
import uuid
from datetime import timedelta

from aiohttp import web
from dotenv import load_dotenv
from livekit import api

from voice_agent.config import AGENT_NAME, Settings

# Tokens are issued without a login, so by default only this computer may ask for them.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8090


def create_app() -> web.Application:
    names = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
    if missing := [name for name in names if not os.getenv(name)]:
        raise SystemExit(f"Set {', '.join(missing)} in .env.local")

    folder = Settings().web_dir

    async def index(_: web.Request) -> web.FileResponse:
        return web.FileResponse(folder / "index.html")

    app = web.Application()
    app.add_routes(
        [web.get("/", index), web.post("/token", issue_token), web.static("/static", folder)]
    )
    return app


async def issue_token(_: web.Request) -> web.Response:
    """Let one browser into one new room, where the agent joins it."""
    grants = api.VideoGrants(
        room_join=True, room=f"web-{uuid.uuid4().hex}", can_publish_sources=["microphone"]
    )
    dispatch = api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)])
    token = (
        api.AccessToken()
        .with_identity(f"user-{uuid.uuid4().hex[:8]}")
        .with_ttl(timedelta(minutes=10))
        .with_grants(grants)
        .with_room_config(dispatch)
    )
    return web.json_response({"url": os.environ["LIVEKIT_URL"], "token": token.to_jwt()})


if __name__ == "__main__":
    load_dotenv(".env.local")
    web.run_app(
        create_app(),
        host=os.getenv("HOST", DEFAULT_HOST),
        port=int(os.getenv("PORT", DEFAULT_PORT)),
    )

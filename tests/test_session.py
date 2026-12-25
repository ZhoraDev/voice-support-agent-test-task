import asyncio
from contextlib import suppress

import pytest
from livekit.agents import Agent, AgentSession, APIConnectionError
from livekit.agents.llm import FallbackAdapter

from tests.fakes import FAIL, HANG, ScriptedLLM
from voice_agent.config import Settings
from voice_agent.session import (
    APOLOGY,
    CONNECT_OPTIONS,
    OUTAGE_RECORDING,
    announce_outages,
    create_session,
    recorded_apology,
    with_fallback,
)


async def ask(primary: ScriptedLLM, backup: ScriptedLLM) -> tuple[AgentSession, list[str]]:
    """Ask one question and return everything the agent said aloud."""
    spoken = []
    model = with_fallback([primary, backup], first_token_timeout=0.05)
    async with AgentSession(llm=model, conn_options=CONNECT_OPTIONS) as session:
        announce_outages(session, speak=lambda text, **_: spoken.append(text))
        await session.start(Agent(instructions="test"))
        with suppress(APIConnectionError):
            await asyncio.wait_for(session.run(user_input="Hello?"), 1)
        await asyncio.sleep(0.05)
        spoken += [
            item.text_content
            for item in session.history.items
            if item.type == "message" and item.role == "assistant"
        ]
    return spoken


@pytest.mark.parametrize("failure", [HANG, FAIL])
async def test_backup_model_answers_when_the_main_one_does_not(failure):
    assert await ask(ScriptedLLM(failure), ScriptedLLM("Backup answer.")) == ["Backup answer."]


@pytest.mark.parametrize("failure", [HANG, FAIL])
async def test_caller_hears_an_apology_when_every_model_is_down(failure):
    assert await ask(ScriptedLLM(failure), ScriptedLLM(failure)) == [APOLOGY]


async def test_session_accepts_every_model_setting(monkeypatch):
    for name in ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.setenv(name, "x" * 32)

    session = create_session(Settings())

    assert isinstance(session.llm, FallbackAdapter)
    assert session.stt.model == Settings().stt_model


async def test_apology_is_a_playable_recording():
    frames = [frame async for frame in recorded_apology()]

    assert OUTAGE_RECORDING.exists()
    assert 3 < sum(frame.duration for frame in frames) < 8

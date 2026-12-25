import asyncio
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace

import pytest
from livekit.agents import Agent, AgentSession, APIConnectionError
from livekit.agents.llm import FallbackAdapter
from livekit.agents.voice import SpeechHandle

from tests.fakes import FAIL, HANG, ScriptedLLM, texts
from voice_agent.config import Settings
from voice_agent.session import (
    APOLOGY,
    CONNECT_OPTIONS,
    announce_outages,
    answer_text_once_audible,
    create_session,
    recorded_apology,
    room_options,
    with_fallback,
)


async def ask(primary: ScriptedLLM, backup: ScriptedLLM) -> tuple[list[str], list[str]]:
    """Ask one question; return the replies of the models and the lines spoken by code."""
    spoken = []

    def speak(text: str, **_) -> SpeechHandle:
        spoken.append(text)
        return SpeechHandle.create()

    model = with_fallback([primary, backup], first_token_timeout=0.05)
    async with AgentSession(llm=model, conn_options=CONNECT_OPTIONS) as session:
        announce_outages(session, speak)
        await session.start(Agent(instructions="test"))
        with suppress(APIConnectionError):
            await asyncio.wait_for(session.run(user_input="Hello?"), 1)
        await asyncio.sleep(0.05)
        return texts(session.history, "assistant"), spoken


@pytest.mark.parametrize("failure", [HANG, FAIL])
async def test_backup_model_answers_when_the_main_one_does_not(failure):
    replies, spoken = await ask(ScriptedLLM(failure), ScriptedLLM("Backup answer."))

    assert replies == ["Backup answer."]
    assert spoken == []


@pytest.mark.parametrize("failure", [HANG, FAIL])
async def test_caller_hears_an_apology_when_every_model_is_down(failure):
    replies, spoken = await ask(ScriptedLLM(failure), ScriptedLLM(failure))

    assert replies == []
    assert spoken == [APOLOGY]


async def test_apology_is_a_playable_recording():
    assert 3 < sum([frame.duration async for frame in recorded_apology()]) < 8


class TypedCall:
    """The parts of a session that a typed message touches."""

    def __init__(self) -> None:
        self.room_io = SimpleNamespace(subscribed_fut=asyncio.get_running_loop().create_future())
        self.answered: list[str] = []

    @asynccontextmanager
    async def _claim_user_turn(self):
        yield

    async def interrupt(self) -> None:
        pass

    def generate_reply(self, user_input: str) -> None:
        self.answered.append(user_input)


async def test_typed_message_waits_until_the_browser_hears_the_agent():
    call = TypedCall()
    message = SimpleNamespace(text="Refund?")
    waiting = asyncio.create_task(answer_text_once_audible(call, message))
    await asyncio.sleep(0.01)
    assert call.answered == []

    call.room_io.subscribed_fut.set_result(None)
    await waiting
    assert call.answered == ["Refund?"]


async def test_typed_message_is_answered_even_if_the_browser_never_listens():
    call = TypedCall()

    await answer_text_once_audible(call, SimpleNamespace(text="Refund?"), patience=0.01)

    assert call.answered == ["Refund?"]
    assert not call.room_io.subscribed_fut.cancelled()


async def test_session_is_wired_for_outages_and_interruptions(monkeypatch):
    for name in ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.setenv(name, "x" * 32)

    spoken = []
    monkeypatch.setattr(AgentSession, "say", lambda self, text, **_: spoken.append(text))

    session = create_session(Settings())
    failure = SimpleNamespace(type="llm_error", recoverable=False, error=RuntimeError("down"))
    session.emit("error", SimpleNamespace(error=failure))

    assert isinstance(session.llm, FallbackAdapter)
    assert session.stt.model == Settings().stt_model
    assert session.conn_options is CONNECT_OPTIONS
    assert session.interruption_detection == "adaptive"
    assert session.options.endpointing["max_delay"] == 1.5
    assert spoken == [APOLOGY]


def test_typed_messages_go_through_the_waiting_handler():
    assert room_options().text_input.text_input_cb is answer_text_once_audible

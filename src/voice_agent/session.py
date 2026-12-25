import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from livekit import rtc
from livekit.agents import (
    NOT_GIVEN,
    AgentSession,
    APIConnectOptions,
    ErrorEvent,
    SessionConnectOptions,
    inference,
    llm,
)
from livekit.agents.utils.audio import audio_frames_from_file
from livekit.agents.voice import SpeechHandle
from livekit.agents.voice.room_io import RoomOptions, TextInputEvent, TextInputOptions

from voice_agent.config import Settings
from voice_agent.errors import describe_error

logger = logging.getLogger(__name__)

APOLOGY = (
    "Sorry, I'm having a technical problem and can't answer right now. "
    "Please try again in a few minutes."
)
OUTAGE_RECORDING = Path(__file__).parent / "assets" / "outage.wav"

_answer_text = TextInputOptions().text_input_cb

CONNECT_OPTIONS = SessionConnectOptions(
    # The fallback adapter has already tried every model: more retries only prolong the silence.
    llm_conn_options=APIConnectOptions(max_retry=0),
    # The default of 3 ends the call two seconds into an outage, in the middle of the apology.
    max_unrecoverable_errors=10,
)


def create_session(settings: Settings) -> AgentSession:
    keyterms = list(settings.keyterms)
    models = [
        inference.LLM(model=settings.llm_model),
        inference.LLM(model=settings.backup_llm_model),
    ]
    for model in models:
        model.on("error", _explain)

    session = AgentSession(
        stt=inference.STT(
            model=settings.stt_model,
            language="en",
            extra_kwargs={"keyterms_prompt": keyterms},
            fallback={"model": settings.backup_stt_model, "extra_kwargs": {"keyterm": keyterms}},
        ),
        llm=with_fallback(models),
        tts=inference.TTS(
            model=settings.tts_model,
            voice=settings.tts_voice or NOT_GIVEN,
            language="en",
            extra_kwargs={"latency": "low"},
        ),
        turn_handling={
            "turn_detection": inference.TurnDetector(version="v1"),
            # How long to wait when the model thinks the caller has not finished (default 2.5).
            # Being wrong is cheap: what they say next is joined to what they already said.
            "endpointing": {"max_delay": 1.5},
            # Outside LiveKit Cloud the SDK falls back to plain VAD unless this is explicit.
            "interruption": {"mode": "adaptive"},
        },
        conn_options=CONNECT_OPTIONS,
    )
    announce_outages(session)
    return session


def with_fallback(models: list[llm.LLM], first_token_timeout: float = 1.5) -> llm.FallbackAdapter:
    return llm.FallbackAdapter(models, first_token_timeout=first_token_timeout)


def announce_outages(
    session: AgentSession, speak: Callable[..., SpeechHandle] | None = None
) -> None:
    """Play a recorded apology when nothing can answer: speech synthesis may be down as well."""
    speak = speak or session.say
    apology: SpeechHandle | None = None

    @session.on("error")
    def on_error(event: ErrorEvent) -> None:
        nonlocal apology
        _explain(event.error)
        is_outage = event.error.type in ("llm_error", "stt_error", "tts_error")
        if is_outage and not event.error.recoverable and (apology is None or apology.done()):
            apology = speak(APOLOGY, audio=recorded_apology(), add_to_chat_ctx=False)


def recorded_apology() -> AsyncIterator[rtc.AudioFrame]:
    return audio_frames_from_file(str(OUTAGE_RECORDING), sample_rate=24000)


def room_options() -> RoomOptions:
    return RoomOptions(text_input=TextInputOptions(text_input_cb=answer_text_once_audible))


async def answer_text_once_audible(
    session: AgentSession, event: TextInputEvent, patience: float = 5.0
) -> None:
    """Hold back a typed message until the browser can hear the agent.

    The message interrupts the greeting. In livekit-agents 1.9.7 an interruption before the
    browser has subscribed to the agent's audio leaves the agent silent for the whole call.
    """
    if audible := session.room_io.subscribed_fut:
        await asyncio.wait({audible}, timeout=patience)
    await _answer_text(session, event)


def _explain(failure: llm.LLMError) -> None:
    if message := describe_error(failure.error):
        logger.error(message)

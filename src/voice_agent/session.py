import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from livekit import rtc
from livekit.agents import (
    AgentSession,
    APIConnectOptions,
    ErrorEvent,
    SessionConnectOptions,
    inference,
    llm,
)
from livekit.agents.utils.audio import audio_frames_from_file
from livekit.agents.voice import SpeechHandle

from voice_agent.config import Settings
from voice_agent.errors import describe_error

logger = logging.getLogger(__name__)

APOLOGY = (
    "Sorry, I'm having a technical problem and can't answer right now. "
    "Please try again in a few minutes."
)
OUTAGE_RECORDING = Path(__file__).parent / "assets" / "outage.wav"

# The fallback adapter has already tried every model, so retrying it only prolongs the silence.
CONNECT_OPTIONS = SessionConnectOptions(llm_conn_options=APIConnectOptions(max_retry=0))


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
            voice=settings.tts_voice,
            language="en",
            extra_kwargs={"latency": "low"},
        ),
        turn_handling={
            "turn_detection": inference.TurnDetector(version="v1"),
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
    session: AgentSession, speak: Callable[..., SpeechHandle | None] | None = None
) -> None:
    """Play a recorded apology when nothing can answer: speech synthesis may be down as well."""
    speak = speak or session.say
    apology: SpeechHandle | None = None

    @session.on("error")
    def on_error(event: ErrorEvent) -> None:
        nonlocal apology
        _explain(event.error)
        is_outage = event.error.type in ("llm_error", "stt_error", "tts_error")
        if not is_outage or event.error.recoverable or (apology and not apology.done()):
            return
        apology = speak(
            APOLOGY, audio=recorded_apology(), allow_interruptions=False, add_to_chat_ctx=False
        )


def recorded_apology() -> AsyncIterator[rtc.AudioFrame]:
    return audio_frames_from_file(str(OUTAGE_RECORDING), sample_rate=24000)


def _explain(failure: llm.LLMError) -> None:
    if message := describe_error(failure.error):
        logger.error(message)

import logging

from dotenv import load_dotenv
from livekit.agents import (
    AgentServer,
    AgentSession,
    ErrorEvent,
    JobContext,
    JobProcess,
    cli,
    inference,
)

from voice_agent.assembly import completer, create_agent
from voice_agent.config import Settings
from voice_agent.errors import describe_error
from voice_agent.retrieval.loading import load_retriever

load_dotenv(".env.local")

logger = logging.getLogger("voice_agent")
# Every idle process holds its own copy of the embedding model.
server = AgentServer(num_idle_processes=1)


def prewarm(process: JobProcess) -> None:
    settings = Settings.from_env()
    retriever = load_retriever(settings.kb_dir, settings.embedding_model)
    retriever.search("warm up")
    process.userdata["retriever"] = retriever


server.setup_fnc = prewarm


def create_session(settings: Settings) -> AgentSession:
    return AgentSession(
        stt=inference.STT(
            model=settings.stt_model,
            language="en",
            extra_kwargs={"keyterms_prompt": list(settings.keyterms)},
        ),
        llm=inference.LLM(model=settings.llm_model),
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
    )


@server.rtc_session(agent_name="voice-support-agent")
async def support_call(ctx: JobContext) -> None:
    settings = Settings.from_env()
    session = create_session(settings)

    @session.on("error")
    def explain_error(event: ErrorEvent) -> None:
        if message := describe_error(event.error.error):
            logger.error(message)

    complete = completer(inference.LLM(model=settings.llm_model))
    agent = create_agent(settings, ctx.proc.userdata["retriever"], complete)
    await session.start(agent, room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)

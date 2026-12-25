import logging

from dotenv import load_dotenv
from livekit.agents import AgentServer, AgentSession, ErrorEvent, JobContext, cli, inference

from voice_agent.agent import SupportAgent
from voice_agent.config import Settings
from voice_agent.errors import describe_error

load_dotenv(".env.local")

logger = logging.getLogger("voice_agent")
server = AgentServer()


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
    session = create_session(Settings.from_env())

    @session.on("error")
    def explain_error(event: ErrorEvent) -> None:
        if message := describe_error(event.error.error):
            logger.error(message)

    await session.start(SupportAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)

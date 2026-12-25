from datetime import datetime

from dotenv import load_dotenv
from livekit.agents import AgentServer, JobContext, JobProcess, cli, inference

from voice_agent.assembly import check_workflow, completer, create_agent
from voice_agent.claims import correct_false_claims
from voice_agent.config import AGENT_NAME, Settings
from voice_agent.metrics.recorder import TurnRecorder
from voice_agent.retrieval.loading import load_retriever
from voice_agent.session import create_session, room_options

load_dotenv(".env.local")
# On import, because `lk` does not run this file as a script.
check_workflow(Settings.from_env())

server = AgentServer(
    # Every idle process holds its own copy of the embedding model.
    num_idle_processes=1,
    # The first start downloads that model, about 200 MB.
    initialize_process_timeout=600,
)


def prewarm(process: JobProcess) -> None:
    settings = Settings.from_env()
    retriever = load_retriever(settings.kb_dir, settings.embedding_model, settings.qdrant_url)
    retriever.search("warm up")
    process.userdata["retriever"] = retriever


server.setup_fnc = prewarm


@server.rtc_session(agent_name=AGENT_NAME)
async def support_call(ctx: JobContext) -> None:
    settings = Settings.from_env()
    session = create_session(settings)
    rewriter = inference.LLM(model=settings.llm_model)
    agent = create_agent(settings, ctx.proc.userdata["retriever"], completer(rewriter))
    recording = settings.runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{settings.workflow}.jsonl"
    recorder = TurnRecorder(recording, agent.node_timings)
    recorder.include(rewriter)
    recorder.attach(session)
    correct_false_claims(session, agent.tickets, settings.decision_model)
    await session.start(agent, room=ctx.room, room_options=room_options())


if __name__ == "__main__":
    cli.run_app(server)

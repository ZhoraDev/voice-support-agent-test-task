from datetime import datetime

from dotenv import load_dotenv
from livekit.agents import AgentServer, JobContext, JobProcess, cli, inference

from voice_agent.assembly import check_workflow, completer, create_agent
from voice_agent.config import AGENT_NAME, Settings
from voice_agent.metrics.recorder import TurnRecorder
from voice_agent.retrieval.loading import load_retriever
from voice_agent.session import create_session, room_options
from voice_agent.workflow.spec import WorkflowError

load_dotenv(".env.local")

# Every idle process holds its own copy of the embedding model.
server = AgentServer(num_idle_processes=1)


def prewarm(process: JobProcess) -> None:
    settings = Settings.from_env()
    retriever = load_retriever(settings.kb_dir, settings.embedding_model)
    retriever.search("warm up")
    process.userdata["retriever"] = retriever


server.setup_fnc = prewarm


@server.rtc_session(agent_name=AGENT_NAME)
async def support_call(ctx: JobContext) -> None:
    settings = Settings.from_env()
    session = create_session(settings)
    complete = completer(inference.LLM(model=settings.llm_model))
    agent = create_agent(settings, ctx.proc.userdata["retriever"], complete)
    recording = settings.runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{settings.workflow}.jsonl"
    TurnRecorder(recording, agent.node_timings).attach(session)
    await session.start(agent, room=ctx.room, room_options=room_options())


if __name__ == "__main__":
    try:
        check_workflow(Settings.from_env())
    except (OSError, WorkflowError) as error:
        raise SystemExit(f"Workflow problem: {error}") from None
    cli.run_app(server)

from livekit.agents import ChatContext, llm

from voice_agent.agent import SupportAgent
from voice_agent.config import Settings
from voice_agent.conversation import last_reply_heard, user_turns
from voice_agent.retrieval.rewrite import Complete, QueryRewriter
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.tools.adapter import as_function_tools
from voice_agent.tools.registry import ToolRegistry
from voice_agent.tools.tickets import TicketDesk
from voice_agent.workflow.nodes import retrieve_node, rewrite_node
from voice_agent.workflow.runner import WorkflowRunner
from voice_agent.workflow.spec import RESPOND, load_workflow


def create_agent(
    settings: Settings, retriever: HybridRetriever, complete: Complete
) -> SupportAgent:
    rewriter = QueryRewriter(complete)
    handlers = {"rewrite": rewrite_node(rewriter), "retrieve": retrieve_node(retriever)}
    spec = load_workflow(
        settings.workflows_dir / f"{settings.workflow}.yaml", node_types={*handlers, RESPOND}
    )
    desk = TicketDesk(
        turn=lambda: user_turns(agent.session.history),
        last_reply_heard=lambda: last_reply_heard(agent.session.history),
    )
    registry = ToolRegistry(desk.tools())
    agent = SupportAgent(
        WorkflowRunner(spec, handlers),
        rewriter,
        tools=as_function_tools(registry, registry.names(writes=True)),
    )
    return agent


def completer(model: llm.LLM) -> Complete:
    """Adapt a LiveKit model to a plain "system and user text in, text out" call."""

    async def complete(system: str, user: str) -> str:
        chat_ctx = ChatContext.empty()
        chat_ctx.add_message(role="system", content=system)
        chat_ctx.add_message(role="user", content=user)
        return (await model.chat(chat_ctx=chat_ctx).collect()).text

    return complete

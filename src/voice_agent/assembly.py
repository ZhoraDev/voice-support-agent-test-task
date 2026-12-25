from livekit.agents import ChatContext, llm

from voice_agent.agent import SupportAgent
from voice_agent.config import Settings
from voice_agent.conversation import last_reply_heard, user_turns
from voice_agent.retrieval.rewrite import Complete, QueryRewriter
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.tools.adapter import as_function_tools
from voice_agent.tools.registry import ToolRegistry
from voice_agent.tools.support import support_tools
from voice_agent.tools.tickets import TicketDesk
from voice_agent.workflow.nodes import retrieve_node, rewrite_node, tool_node
from voice_agent.workflow.runner import WorkflowRunner
from voice_agent.workflow.spec import RESPOND, load_workflow


def create_agent(
    settings: Settings,
    retriever: HybridRetriever,
    complete: Complete,
    rewrite_timeout: float = 0.1,
) -> SupportAgent:
    desk = TicketDesk(
        turn=lambda: user_turns(agent.session.history),
        last_reply_heard=lambda: last_reply_heard(agent.session.history),
    )
    registry = ToolRegistry([*support_tools(), *desk.tools()])
    rewriter = QueryRewriter(complete, rewrite_timeout)
    handlers = {
        "rewrite": rewrite_node(rewriter),
        "retrieve": retrieve_node(retriever),
        "tool": tool_node(registry),
    }
    # The graph may run for a reply that is thrown away, so it only gets tools without side effects.
    spec = load_workflow(
        settings.workflows_dir / f"{settings.workflow}.yaml",
        node_types={*handlers, RESPOND},
        tool_names=registry.names(writes=False),
    )
    agent = SupportAgent(
        WorkflowRunner(spec, handlers),
        rewriter,
        inputs={"customer_id": settings.customer_id},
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

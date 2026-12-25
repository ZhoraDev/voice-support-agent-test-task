from livekit.agents import ChatContext, llm

from voice_agent.agent import SupportAgent
from voice_agent.config import Settings
from voice_agent.conversation import heard_and_answered
from voice_agent.retrieval.rewrite import Complete, QueryRewriter
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.tools.adapter import as_function_tools
from voice_agent.tools.registry import ToolRegistry
from voice_agent.tools.support import support_tools
from voice_agent.tools.tickets import TicketDesk
from voice_agent.workflow.nodes import retrieve_node, rewrite_node, tool_node
from voice_agent.workflow.runner import WorkflowRunner
from voice_agent.workflow.spec import RESPOND, WorkflowSpec, load_workflow

_NODE_TYPES = {"rewrite", "retrieve", "tool", RESPOND}


def check_workflow(settings: Settings) -> WorkflowSpec:
    """Load the selected workflow; run at startup, so that a mistake never reaches a caller."""
    return load_workflow(
        settings.workflows_dir / f"{settings.workflow}.yaml",
        _NODE_TYPES,
        support_tools(),
        inputs={"customer_id"},
    )


def create_agent(
    settings: Settings,
    retriever: HybridRetriever,
    complete: Complete,
    rewrite_timeout: float = 0.25,
) -> SupportAgent:
    desk = TicketDesk(lambda read_out: heard_and_answered(agent.session.history, read_out))
    graph_tools, model_tools = support_tools(), desk.tools()
    registry = ToolRegistry([*graph_tools, *model_tools])
    rewriter = QueryRewriter(complete, rewrite_timeout)
    runner = WorkflowRunner(
        check_workflow(settings),
        {
            "rewrite": rewrite_node(rewriter),
            "retrieve": retrieve_node(retriever),
            "tool": tool_node(registry),
        },
    )
    agent = SupportAgent(
        runner,
        rewriter,
        desk,
        inputs={"customer_id": settings.customer_id},
        tools=as_function_tools(registry, [tool.name for tool in model_tools]),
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

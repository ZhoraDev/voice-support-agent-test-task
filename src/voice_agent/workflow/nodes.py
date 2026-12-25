import asyncio

from voice_agent.retrieval.rewrite import QueryRewriter
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.workflow.runner import NodeHandler, TurnState
from voice_agent.workflow.spec import NodeSpec


def rewrite_node(rewriter: QueryRewriter) -> NodeHandler:
    async def handle(node: NodeSpec, state: TurnState) -> None:
        state.rewritten = await rewriter.rewrite(state.question, state.history)

    return handle


def retrieve_node(retriever: HybridRetriever) -> NodeHandler:
    async def handle(node: NodeSpec, state: TurnState) -> None:
        state.hits = await asyncio.to_thread(retriever.search, state.question, state.rewritten)

    return handle

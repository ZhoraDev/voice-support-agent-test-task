import asyncio

from voice_agent.retrieval.search import HybridRetriever
from voice_agent.workflow.runner import NodeHandler, TurnState
from voice_agent.workflow.spec import NodeSpec


def retrieve_node(retriever: HybridRetriever) -> NodeHandler:
    async def handle(node: NodeSpec, state: TurnState) -> None:
        state.hits = await asyncio.to_thread(retriever.search, state.question, state.rewritten)

    return handle

import asyncio
import json
from collections.abc import Mapping
from functools import reduce
from operator import getitem
from typing import Any

from voice_agent.retrieval.rewrite import QueryRewriter
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.tools.registry import ToolRegistry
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


def tool_node(registry: ToolRegistry) -> NodeHandler:
    """Call a read-only tool; a successful answer is remembered for the rest of the call."""
    remembered: dict[str, dict[str, Any]] = {}

    async def handle(node: NodeSpec, state: TurnState) -> None:
        args = _resolve(node.args, {**state.inputs, **state.facts})
        key = json.dumps([node.tool, args], sort_keys=True)
        if key not in remembered:
            remembered[key] = (await registry.call(node.tool, args)).data
        state.facts.update(remembered[key])

    return handle


def _resolve(args: Mapping[str, Any], known: Mapping[str, Any]) -> dict[str, Any]:
    return {name: _lookup(value, known) for name, value in args.items()}


def _lookup(value: Any, known: Mapping[str, Any]) -> Any:
    """Replace `$customer.subscription_id` with that value; keep anything else as written."""
    if not (isinstance(value, str) and value.startswith("$")):
        return value
    return reduce(getitem, value.removeprefix("$").split("."), known)

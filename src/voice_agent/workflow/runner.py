import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from voice_agent.retrieval.search import Hit
from voice_agent.workflow.spec import RESPOND, NodeSpec, WorkflowSpec

logger = logging.getLogger(__name__)


@dataclass
class TurnState:
    """Everything the graph learns while preparing one reply."""

    question: str
    history: list[str] = field(default_factory=list)
    rewritten: str | None = None
    # Known before the graph starts, and found by it.
    inputs: dict[str, Any] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)
    hits: list[Hit] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


NodeHandler = Callable[[NodeSpec, TurnState], Awaitable[None]]


class WorkflowRunner:
    def __init__(self, spec: WorkflowSpec, handlers: Mapping[str, NodeHandler]) -> None:
        self._spec = spec
        self._handlers = handlers

    async def run(self, state: TurnState) -> None:
        """Fill the state node by node. A failed node ends the walk, so the reply can admit it."""
        name = self._spec.start
        while (node := self._spec.nodes[name]).type != RESPOND:
            started = time.perf_counter()
            try:
                async with asyncio.timeout(node.timeout):
                    await self._handlers[node.type](node, state)
            except Exception:
                logger.warning("workflow node '%s' failed", name, exc_info=True)
                state.failures.append(name)
                return
            finally:
                state.timings[name] = time.perf_counter() - started
            name = _next_node(node, state)


def _next_node(node: NodeSpec, state: TurnState) -> str:
    return next(edge.to for edge in node.next if edge.when is None or state.facts.get(edge.when))

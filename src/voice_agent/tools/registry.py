import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


class ToolFailure(Exception):
    """A failure described in words that the model may see."""


@dataclass(frozen=True)
class ToolResult:
    data: dict[str, Any]
    # Spoken word for word instead of a reply by the model.
    say: str | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Awaitable[ToolResult]]
    writes: bool = False


class ToolRegistry:
    """The single place where both the model and the workflow graph find their tools."""

    def __init__(self, tools: Iterable[Tool], timeout: float = 5.0) -> None:
        self._timeout = timeout
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"tool '{tool.name}' is registered twice")
            self._tools[tool.name] = tool

    def names(self, writes: bool) -> list[str]:
        return [tool.name for tool in self._tools.values() if tool.writes == writes]

    def get(self, name: str) -> Tool:
        return self._tools[name]

    async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolFailure(f"unknown tool: {name}")
        if missing := [key for key in tool.parameters.get("required", []) if key not in args]:
            raise ToolFailure(f"{name} needs: {', '.join(missing)}")
        known = {key: args[key] for key in tool.parameters["properties"] if key in args}
        try:
            async with asyncio.timeout(self._timeout):
                return await tool.handler(**known)
        except ToolFailure:
            raise
        except TimeoutError as error:
            raise ToolFailure(f"{name} did not respond in time") from error
        except Exception as error:
            logger.exception("tool %s failed", name)
            raise ToolFailure(f"{name} is unavailable right now") from error

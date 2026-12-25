from typing import Any

from livekit.agents import FunctionToolsExecutedEvent, RunContext, ToolError, function_tool

from voice_agent.tools.registry import ToolFailure, ToolRegistry

# Speech covers a pause only when it gets long; earlier it just delays the result.
FILLER = "One moment, please."
FILLER_DELAY = 1.5


def as_function_tools(registry: ToolRegistry, names: list[str]) -> list[Any]:
    return [_as_function_tool(registry, name) for name in names]


def _as_function_tool(registry: ToolRegistry, name: str) -> Any:
    tool = registry.get(name)

    async def call(raw_arguments: dict[str, object], ctx: RunContext) -> dict[str, Any]:
        if tool.writes:
            try:
                ctx.disallow_interruptions()
            except RuntimeError as error:
                raise ToolError("the user interrupted, nothing was done") from error
        try:
            async with ctx.with_filler(FILLER, delay=FILLER_DELAY):
                result = await registry.call(name, raw_arguments)
        except ToolFailure as failure:
            raise ToolError(str(failure)) from failure
        if result.say:
            ctx.session.once("function_tools_executed", _keep_model_silent)
            ctx.session.say(result.say)
        return result.data

    return function_tool(
        call,
        raw_schema={
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    )


def _keep_model_silent(event: FunctionToolsExecutedEvent) -> None:
    event.cancel_tool_reply()

import asyncio

import pytest
from livekit.agents import ToolError

from voice_agent.tools.adapter import as_function_tools
from voice_agent.tools.registry import Tool, ToolFailure, ToolRegistry, ToolResult
from voice_agent.tools.support import support_tools

SCHEMA = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}


def tool(name="lookup", handler=None, writes=False) -> Tool:
    async def echo(id: str) -> ToolResult:
        return ToolResult({"id": id})

    return Tool(name, "Looks something up.", SCHEMA, handler or echo, writes)


async def test_call_returns_the_result():
    assert (await ToolRegistry([tool()]).call("lookup", {"id": "7"})).data == {"id": "7"}


async def test_support_tools_return_what_they_declare():
    for item, args in zip(
        support_tools(delay=0), ({"customer_id": "C-100"}, {"subscription_id": "S-1"}), strict=True
    ):
        assert set((await item.handler(**args)).data) == set(item.provides)


def test_two_tools_cannot_share_a_name():
    with pytest.raises(ValueError, match="lookup"):
        ToolRegistry([tool(), tool()])


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [("lookup", {}, "lookup needs: id"), ("nope", {}, "unknown tool: nope")],
)
async def test_wrong_calls_are_explained_to_the_model(name, args, message):
    with pytest.raises(ToolFailure, match=message):
        await ToolRegistry([tool()]).call(name, args)


async def test_invented_arguments_are_ignored():
    result = await ToolRegistry([tool()]).call("lookup", {"id": "7", "urgent": True})

    assert result.data == {"id": "7"}


async def test_hung_tool_is_cut_off():
    async def hung(id: str) -> ToolResult:
        await asyncio.sleep(60)

    with pytest.raises(ToolFailure, match="did not respond"):
        await ToolRegistry([tool(handler=hung)], timeout=0.01).call("lookup", {"id": "7"})


async def test_crash_does_not_leak_its_details():
    async def broken(id: str) -> ToolResult:
        raise RuntimeError("password=123")

    with pytest.raises(ToolFailure) as failure:
        await ToolRegistry([tool(handler=broken)]).call("lookup", {"id": "7"})

    assert "password" not in str(failure.value)


async def test_support_tools_chain_from_customer_to_subscription():
    registry = ToolRegistry(support_tools(delay=0))

    customer = (await registry.call("lookup_customer", {"customer_id": "C-100"})).data["customer"]
    result = await registry.call(
        "get_subscription", {"subscription_id": customer["subscription_id"]}
    )

    assert result.data["subscription"]["purchased_days_ago"] == 5


async def test_unknown_customer_is_empty_rather_than_an_error():
    registry = ToolRegistry(support_tools(delay=0))

    assert (await registry.call("lookup_customer", {"customer_id": "?"})).data == {"customer": None}


async def test_write_does_not_start_once_the_user_has_interrupted():
    class InterruptedCall:
        def disallow_interruptions(self):
            raise RuntimeError("already interrupted")

    started = []

    async def write(id: str) -> ToolResult:
        started.append(id)

    [submit] = as_function_tools(ToolRegistry([tool("submit", write, writes=True)]), ["submit"])

    with pytest.raises(ToolError, match="interrupted"):
        await submit(raw_arguments={"id": "7"}, ctx=InterruptedCall())
    assert started == []

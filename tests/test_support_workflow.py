import asyncio

import pytest
from livekit.agents import AgentSession

from tests.fakes import ScriptedLLM, context_before_question
from voice_agent.assembly import create_agent
from voice_agent.config import Settings
from voice_agent.tools.registry import Tool, ToolRegistry, ToolResult
from voice_agent.tools.support import support_tools
from voice_agent.workflow.context import build_context
from voice_agent.workflow.nodes import tool_node
from voice_agent.workflow.runner import TurnState, WorkflowRunner
from voice_agent.workflow.spec import load_workflow

QUESTION = "Can I get my money back?"


class CountingRegistry(ToolRegistry):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    async def call(self, name, args):
        self.calls.append(name)
        return await super().call(name, args)


@pytest.fixture
def registry():
    return CountingRegistry(support_tools(delay=0))


def runner(registry) -> WorkflowRunner:
    async def nothing(node, state):
        pass

    handlers = {"rewrite": nothing, "retrieve": nothing, "tool": tool_node(registry)}
    path = Settings().workflows_dir / "support.yaml"
    spec = load_workflow(path, {*handlers, "respond"}, support_tools(), {"customer_id"})
    return WorkflowRunner(spec, handlers)


async def test_known_customer_gets_their_subscription(registry):
    state = TurnState(QUESTION, inputs={"customer_id": "C-100"})

    await runner(registry).run(state)

    assert list(state.timings) == ["rewrite", "retrieve", "crm", "billing"]
    assert "purchased_days_ago: 5" in build_context(state)


async def test_unknown_customer_skips_billing(registry):
    state = TurnState(QUESTION, inputs={"customer_id": "nope"})

    await runner(registry).run(state)

    assert registry.calls == ["lookup_customer"]
    assert "account data" not in build_context(state)


async def test_lookups_are_remembered_for_the_whole_call(registry):
    support = runner(registry)

    for _ in range(2):
        state = TurnState(QUESTION, inputs={"customer_id": "C-100"})
        await support.run(state)

    assert registry.calls == ["lookup_customer", "get_subscription"]
    assert "purchased_days_ago: 5" in build_context(state)


async def test_crm_outage_is_admitted_and_retried_on_the_next_turn():
    attempts = []

    async def flaky(customer_id):
        attempts.append(customer_id)
        if len(attempts) == 1:
            raise ConnectionError("down")
        return ToolResult({"customer": None})

    [crm, billing] = support_tools(delay=0)
    support = runner(ToolRegistry([Tool(crm.name, "", crm.parameters, flaky), billing]))

    first, second = [TurnState(QUESTION, inputs={"customer_id": "C-100"}) for _ in range(2)]
    await support.run(first)
    await support.run(second)

    assert "could not be checked: crm" in build_context(first)
    assert second.failures == []


async def test_missing_input_is_a_failed_node_not_a_crash(registry):
    state = TurnState(QUESTION)

    await runner(registry).run(state)

    assert state.failures == ["crm"]


async def test_customer_id_reaches_the_workflow_but_not_the_model():
    class NoArticles:
        def search(self, question, rewritten):
            return []

    async def no_title(system, user):
        return ""

    llm = ScriptedLLM("Yes, you can.")
    settings = Settings(workflow="support", customer_id="C-200")
    async with AgentSession(llm=llm) as session:
        agent = create_agent(settings, NoArticles(), no_title)
        await session.start(agent, capture_run=True)
        await asyncio.wait_for(session.run(user_input=QUESTION), 3)

    context = context_before_question(llm.requests[0])
    assert "purchased_days_ago: 40" in context
    assert "C-200" not in context

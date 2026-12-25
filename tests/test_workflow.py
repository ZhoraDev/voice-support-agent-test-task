import asyncio
from pathlib import Path

import pytest

from voice_agent.retrieval.search import Hit
from voice_agent.workflow.nodes import retrieve_node
from voice_agent.workflow.runner import TurnState, WorkflowRunner
from voice_agent.workflow.spec import WorkflowError, load_workflow

NODE_TYPES = {"retrieve", "tool", "respond"}
TOOLS = {"lookup_customer"}

BRANCHING = """
name: demo
start: crm
nodes:
  crm:
    type: tool
    tool: lookup_customer
    args: { customer_id: $customer_id }
    next:
      - { when: customer, to: search }
      - { to: respond }
  search: { type: retrieve, next: respond }
  respond: { type: respond }
"""


@pytest.fixture
def load(tmp_path):
    def _load(text: str):
        path = tmp_path / "workflow.yaml"
        path.write_text(text, encoding="utf-8")
        return load_workflow(path, NODE_TYPES, TOOLS)

    return _load


def runner(spec, **handlers):
    async def nothing(node, state):
        pass

    return WorkflowRunner(spec, {"tool": nothing, "retrieve": nothing, **handlers})


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        (BRANCHING.replace("next: respond", "next: billing"), "'search': unknown next node 'bil"),
        (
            BRANCHING.replace("type: retrieve", "type: teleport"),
            "'search': unknown type 'teleport'",
        ),
        (BRANCHING.replace("tool: lookup", "tool: delete"), "'crm': tool 'delete_customer' is not"),
        (BRANCHING.replace("next: respond", "next: crm"), "cycle: crm -> search -> crm"),
        (BRANCHING.replace("      - { to: respond }\n", ""), "'crm': the last edge must be uncond"),
        (BRANCHING.replace("start: crm", "start: greet"), "unknown start node 'greet'"),
        (BRANCHING.replace("next: respond", "nxt: respond"), "nxt"),
        (
            BRANCHING.replace("type: retrieve, next: respond", "type: retrieve"),
            "'search': has no n",
        ),
        ("name: [", "not valid YAML"),
        ("", "Input should be"),
    ],
)
def test_invalid_config_names_the_problem(load, broken, message):
    with pytest.raises(WorkflowError) as error:
        load(broken)

    assert message in str(error.value)


def test_all_config_problems_are_reported_at_once(load):
    broken = BRANCHING.replace("type: retrieve", "type: teleport").replace("tool: look", "tool: x")

    with pytest.raises(WorkflowError) as error:
        load(broken)

    assert "teleport" in str(error.value)
    assert "xup_customer" in str(error.value)


@pytest.mark.parametrize(("customer", "visited"), [({"id": 1}, ["crm", "search"]), (None, ["crm"])])
async def test_branch_follows_the_data(load, customer, visited):
    state = TurnState(question="q", facts={"customer": customer})

    await runner(load(BRANCHING)).run(state)

    assert list(state.timings) == visited


async def test_failed_node_skips_to_the_answer(load):
    async def broken(node, state):
        raise ConnectionError("CRM is down")

    state = TurnState(question="q", facts={"customer": {"id": 1}})
    await runner(load(BRANCHING), tool=broken).run(state)

    assert state.failures == ["crm"]
    assert list(state.timings) == ["crm"]


async def test_hung_node_is_cut_off(load):
    async def hung(node, state):
        await asyncio.sleep(60)

    state = TurnState(question="q")
    spec = load(BRANCHING.replace("type: tool\n", "type: tool\n    timeout: 0.01\n"))
    await asyncio.wait_for(runner(spec, tool=hung).run(state), 1)

    assert state.failures == ["crm"]


async def test_retrieve_searches_by_question_and_rewrite():
    class Retriever:
        def search(self, question, rewritten):
            return [Hit("a", f"{question}|{rewritten}", "https://example.com", "text")]

    state = TurnState(question="and that one?", rewritten="Refunds")
    await retrieve_node(Retriever())(None, state)

    assert [hit.title for hit in state.hits] == ["and that one?|Refunds"]


def test_shipped_workflows_are_valid():
    paths = list(Path("workflows").glob("*.yaml"))

    assert paths
    for path in paths:
        load_workflow(path, NODE_TYPES | {"rewrite"}, {"lookup_customer", "get_subscription"})

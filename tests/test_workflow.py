import asyncio
from pathlib import Path

import pytest

from voice_agent.assembly import check_workflow
from voice_agent.config import Settings
from voice_agent.retrieval.search import Hit
from voice_agent.tools.registry import Tool
from voice_agent.workflow.nodes import retrieve_node
from voice_agent.workflow.runner import TurnState, WorkflowRunner
from voice_agent.workflow.spec import WorkflowError, load_workflow

NODE_TYPES = {"retrieve", "tool", "respond"}
INPUTS = {"customer_id"}


async def unused(**_):
    raise AssertionError("not called while loading")


ID = {"type": "object", "properties": {"customer_id": {}}, "required": ["customer_id"]}
LOOKUP = Tool("lookup_customer", "", ID, unused, provides=("customer",))
SUBMIT = Tool("submit_ticket", "", ID, unused, writes=True)
TOOLS = [LOOKUP, SUBMIT]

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
        return load_workflow(path, NODE_TYPES, TOOLS, INPUTS)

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
        (
            BRANCHING.replace("tool: lookup", "tool: delete"),
            "'crm': unknown tool 'delete_customer'",
        ),
        (
            BRANCHING.replace("lookup_customer", "submit_ticket"),
            "'crm': tool 'submit_ticket' writes",
        ),
        (BRANCHING.replace("{ customer_id:", "{ id:"), "'crm': lookup_customer needs customer_id"),
        (
            BRANCHING.replace("$customer_id }", "$customer_id, x: 1 }"),
            "'crm': lookup_customer has no",
        ),
        (
            BRANCHING.replace("$customer_id", "$costumer_id"),
            "'crm': nothing provides 'costumer_id'",
        ),
        (BRANCHING.replace("when: customer", "when: custmer"), "'crm': nothing provides 'custmer'"),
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


async def test_failed_node_does_not_stop_the_ones_after_it(load):
    async def broken(node, state):
        raise ConnectionError("down")

    spec = load(BRANCHING.replace("      - { to: respond }\n", "      - { to: search }\n"))
    state = TurnState(question="q")
    await runner(spec, tool=broken).run(state)

    assert state.failures == ["crm"]
    assert list(state.timings) == ["crm", "search"]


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
    names = [path.stem for path in Path("workflows").glob("*.yaml")]

    assert {"default", "support"} <= set(names)
    for name in names:
        check_workflow(Settings(workflow=name))


def test_misconfigured_workflow_is_found_before_the_first_call(tmp_path):
    (tmp_path / "typo.yaml").write_text(BRANCHING.replace("when: customer", "when: custmer"))

    with pytest.raises(WorkflowError, match="custmer"):
        check_workflow(Settings(workflow="typo", workflows_dir=tmp_path))

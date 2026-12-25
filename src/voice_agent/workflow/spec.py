from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from voice_agent.tools.registry import Tool

RESPOND = "respond"


class WorkflowError(ValueError):
    pass


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Edge(_Model):
    to: str
    when: str | None = None


class NodeSpec(_Model):
    type: str
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    # The caller hears silence while the graph runs, so a slow node is cut off.
    timeout: float = Field(default=1.0, gt=0)
    next: list[Edge] = Field(default_factory=list)

    @field_validator("next", mode="before")
    @classmethod
    def _accept_a_single_name(cls, value: Any) -> Any:
        return [{"to": value}] if isinstance(value, str) else value


class WorkflowSpec(_Model):
    name: str
    start: str
    nodes: dict[str, NodeSpec]


def load_workflow(
    path: Path, node_types: Collection[str], tools: Collection[Tool], inputs: Collection[str]
) -> WorkflowSpec:
    """Read a workflow and report all mistakes in names, edges and tool arguments at once.

    Fields inside a value, like `subscription_id` in `$customer.subscription_id`, are only known
    during a call; there a wrong one fails its node.
    """
    try:
        spec = WorkflowSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except yaml.YAMLError as error:
        raise WorkflowError(f"{path}: not valid YAML: {error}") from error
    except ValidationError as error:
        raise WorkflowError(f"{path}: {error}") from error

    problems = _find_problems(spec, node_types, {tool.name: tool for tool in tools}, inputs)
    if problems:
        raise WorkflowError("\n".join([f"{path}:", *(f"- {problem}" for problem in problems)]))
    return spec


def _find_problems(
    spec: WorkflowSpec,
    node_types: Collection[str],
    tools: Mapping[str, Tool],
    inputs: Collection[str],
) -> list[str]:
    facts = {
        name
        for node in spec.nodes.values()
        if node.tool in tools
        for name in tools[node.tool].provides
    }
    problems = [] if spec.start in spec.nodes else [f"unknown start node '{spec.start}'"]
    for name, node in spec.nodes.items():
        found = _edge_problems(node, spec.nodes, facts)
        if node.type not in node_types:
            found.append(f"unknown type '{node.type}'")
        if node.type == "tool":
            found += _tool_problems(node, tools, {*inputs, *facts})
        problems += [f"node '{name}': {problem}" for problem in found]
    # Without the problems above, no cycle means that every path ends in a respond node.
    if not problems and (cycle := _find_cycle(spec, [spec.start])):
        problems.append(f"cycle: {' -> '.join(cycle)}")
    return problems


def _edge_problems(node: NodeSpec, nodes: Collection[str], facts: Collection[str]) -> list[str]:
    problems = [f"unknown next node '{edge.to}'" for edge in node.next if edge.to not in nodes]
    problems += [
        f"nothing provides '{edge.when}'"
        for edge in node.next
        if edge.when is not None and edge.when not in facts
    ]
    if node.type != RESPOND and not node.next:
        problems.append("has no next node")
    if node.next and node.next[-1].when is not None:
        problems.append("the last edge must be unconditional")
    return problems


def _tool_problems(node: NodeSpec, tools: Mapping[str, Tool], known: Collection[str]) -> list[str]:
    tool = tools.get(node.tool or "")
    if tool is None:
        return [f"unknown tool '{node.tool}'"]
    if tool.writes:
        return [f"tool '{node.tool}' writes, and the graph may run for a reply nobody hears"]
    problems = [
        f"{tool.name} needs {name}" for name in tool.parameters["required"] if name not in node.args
    ]
    problems += [
        f"{tool.name} has no argument {name}"
        for name in node.args
        if name not in tool.parameters["properties"]
    ]
    references = [value for value in node.args.values() if str(value).startswith("$")]
    roots = [reference.removeprefix("$").split(".")[0] for reference in references]
    return problems + [f"nothing provides '{root}'" for root in roots if root not in known]


def _find_cycle(spec: WorkflowSpec, path: list[str]) -> list[str] | None:
    for edge in spec.nodes[path[-1]].next:
        if edge.to in path:
            return [*path[path.index(edge.to) :], edge.to]
        if cycle := _find_cycle(spec, [*path, edge.to]):
            return cycle
    return None

from collections.abc import Collection
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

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
    path: Path, node_types: Collection[str], tool_names: Collection[str] = ()
) -> WorkflowSpec:
    """Read a workflow and reject any mistake now rather than in the middle of a call."""
    try:
        spec = WorkflowSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except yaml.YAMLError as error:
        raise WorkflowError(f"{path}: not valid YAML: {error}") from error
    except ValidationError as error:
        raise WorkflowError(f"{path}: {error}") from error

    problems = _find_problems(spec, node_types, tool_names)
    if problems:
        raise WorkflowError("\n".join([f"{path}:", *(f"- {problem}" for problem in problems)]))
    return spec


def _find_problems(
    spec: WorkflowSpec, node_types: Collection[str], tool_names: Collection[str]
) -> list[str]:
    problems = []
    if spec.start not in spec.nodes:
        problems.append(f"unknown start node '{spec.start}'")
    for name, node in spec.nodes.items():
        if node.type not in node_types:
            problems.append(f"node '{name}': unknown type '{node.type}'")
        if node.type == "tool" and node.tool not in tool_names:
            problems.append(f"node '{name}': tool '{node.tool}' is not a read-only tool")
        problems += [
            f"node '{name}': unknown next node '{edge.to}'"
            for edge in node.next
            if edge.to not in spec.nodes
        ]
        if node.type != RESPOND:
            if not node.next:
                problems.append(f"node '{name}': has no next node")
            elif node.next[-1].when is not None:
                problems.append(f"node '{name}': the last edge must be unconditional")
    # Without the problems above, no cycle means that every path ends in a respond node.
    if not problems and (cycle := _find_cycle(spec, [spec.start])):
        problems.append(f"cycle: {' -> '.join(cycle)}")
    return problems


def _find_cycle(spec: WorkflowSpec, path: list[str]) -> list[str] | None:
    for edge in spec.nodes[path[-1]].next:
        if edge.to in path:
            return [*path[path.index(edge.to) :], edge.to]
        if cycle := _find_cycle(spec, [*path, edge.to]):
            return cycle
    return None

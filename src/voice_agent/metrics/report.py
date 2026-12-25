"""Summarize recorded calls: uv run python -m voice_agent.metrics.report [folder]"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from voice_agent.config import Settings

Row = dict[str, Any]


def _graph(row: Row) -> float:
    return sum(row["nodes"].values())


_STAGES: dict[str, Callable[[Row], float]] = {
    "end of speech to first sound": lambda row: row["response"],
    "  final transcript": lambda row: row["transcription_delay"],
    "  end of turn, with transcript": lambda row: row["end_of_turn_delay"],
    "  workflow graph": _graph,
    "  model, first token": lambda row: max(row["llm_node_ttft"] - _graph(row), 0.0),
    "  rest of the first sentence": lambda row: row["llm_node_ttfs"] - row["llm_node_ttft"],
    "  speech synthesis, first sound": lambda row: row["tts_node_ttfb"],
}


def load_rows(folder: Path) -> list[Row]:
    return [
        {"call": path.stem, **json.loads(line)}
        for path in sorted(folder.glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def summarize(rows: list[Row]) -> dict[str, tuple[int, float, float]]:
    """Return the count, median and 95th percentile of every stage."""
    turns = [row for row in rows if row["kind"] == "turn"]
    samples = {name: _collect(turns, stage) for name, stage in _STAGES.items()}
    samples["interruption detected"] = [
        row["detection_delay"] for row in rows if row["kind"] == "interruption"
    ]
    return {
        name: (len(values), float(np.percentile(values, 50)), float(np.percentile(values, 95)))
        for name, values in samples.items()
        if values
    }


def _collect(turns: list[Row], stage: Callable[[Row], float]) -> list[float]:
    values = []
    for turn in turns:
        try:
            values.append(stage(turn))
        except KeyError:  # a line spoken by code skips the model or the graph
            continue
    return values


def render(rows: list[Row]) -> str:
    lines = [f"{'stage, seconds':34}{'n':>4}{'p50':>8}{'p95':>8}"]
    for name, (count, p50, p95) in summarize(rows).items():
        lines.append(f"{name:34}{count:4}{p50:8.2f}{p95:8.2f}")
    # Rows hold the running total of a call, so the last one is the whole call.
    totals = {row["call"]: row["cost_usd"] for row in rows if "cost_usd" in row}
    costs = [cost for cost in totals.values() if cost is not None]
    if costs:
        lines.append(f"${np.mean(costs):.3f} per call on average, {len(costs)} calls")
    if unknown := len(totals) - len(costs):
        lines[-1] += f", {unknown} with an unknown price"
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(load_rows(Path(sys.argv[1]) if len(sys.argv) > 1 else Settings().runs_dir)))

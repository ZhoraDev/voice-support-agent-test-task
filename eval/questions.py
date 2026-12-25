"""Evaluation questions from WixQA (see kb/LICENSE).

human: written by people; prompts and search weights were tuned on them.
synthetic: generated from the articles; never used for tuning.
unanswerable: near the topic, but the answer is outside the knowledge base.
off_topic: nothing to do with it.
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    kind: str
    question: str
    reference: str
    article_ids: list[str]


def load_questions(*kinds: str) -> list[Question]:
    path = Path(__file__).with_name("questions.jsonl")
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return [Question(**row) for row in rows if row["kind"] in kinds]

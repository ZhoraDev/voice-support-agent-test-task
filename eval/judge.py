"""Grade answers with a second model that reads the same articles as the agent."""

import math
import re
from dataclasses import dataclass

from voice_agent.retrieval.rewrite import Complete

JUDGE_MODEL = "openai/gpt-6-luna"
VERDICTS = ("GOOD", "CLARIFY", "ABSTAINED", "MISLEADING")

PROMPT = """\
You grade a VOICE support agent. It must be brief: giving the correct first step and offering to \
continue is a full answer.
You get the question, an expert reference and the help-center articles the agent was given. The \
articles are the source of truth; references may be older, shorter or missing. Reply with one \
word first, then one short reason:
GOOD - the answer addresses the question and everything it states is supported by the articles or \
the reference.
CLARIFY - the question is ambiguous and the agent asks a sensible question instead of answering.
MISLEADING - it states something that contradicts both or is not supported by either, or it \
answers a different problem than the one asked.
ABSTAINED - it says it has no information."""


@dataclass(frozen=True)
class Verdict:
    label: str
    reason: str


async def grade(
    judge: Complete, *, question: str, answer: str, context: str, reference: str
) -> Verdict:
    reply = await judge(
        PROMPT,
        f"ARTICLES\n{context}\n\nQUESTION: {question}\nREFERENCE: {reference or 'none'}\n"
        f"AGENT ANSWER: {answer}",
    )
    return parse_verdict(reply)


def parse_verdict(reply: str) -> Verdict:
    match = re.match(rf"\W*({'|'.join(VERDICTS)})\W*(.*)", reply.strip(), re.DOTALL)
    if not match:
        raise ValueError(f"the judge gave no verdict: {reply[:80]!r}")
    return Verdict(match[1], match[2].strip())


def confidence_interval(successes: int, total: int) -> tuple[float, float]:
    """95% Wilson interval for a proportion."""
    z = 1.96
    share = successes / total
    center = (share + z**2 / (2 * total)) / (1 + z**2 / total)
    margin = z * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2))
    margin /= 1 + z**2 / total
    return center - margin, center + margin

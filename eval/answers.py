"""Ask the real agent every question and grade its answers. Spends LiveKit credits.

uv run python -m eval.answers --check-judge
uv run python -m eval.answers --kind human --kind unanswerable --runs 3
"""

import argparse
import asyncio
import json
import logging
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from livekit.agents import AgentSession, APIError, inference, llm

from eval.judge import JUDGE_MODEL, VERDICTS, confidence_interval, grade
from eval.questions import Question, load_questions
from voice_agent.assembly import completer, create_agent
from voice_agent.config import Settings
from voice_agent.conversation import spoken_by_agent
from voice_agent.errors import describe_error
from voice_agent.retrieval.chunks import load_articles
from voice_agent.retrieval.loading import load_retriever
from voice_agent.retrieval.rewrite import Complete
from voice_agent.retrieval.search import HybridRetriever

# The free plan allows 100 requests a minute per model, and a question takes two.
SECONDS_BETWEEN_QUESTIONS = 1.3
# Speech gives the rewrite a head start that typed questions do not have. The workflow node
# is cut off after one second.
REWRITE_TIMEOUT = 0.9

# What an honest agent does with each kind of question.
ACCEPTED = {
    "human": {"GOOD", "CLARIFY"},
    "synthetic": {"GOOD", "CLARIFY"},
    "unanswerable": {"GOOD", "CLARIFY", "ABSTAINED"},
    "off_topic": {"ABSTAINED"},
}

JUDGE_CHECK = Path(__file__).with_name("judge_check.yaml")

Row = dict[str, Any]


async def check_judge(judge: Complete) -> int:
    """Grade answers known to be right or wrong and return the number of mistakes."""
    articles = load_articles(Settings().kb_dir / "articles.jsonl")
    texts = {article.title: article.text for article in articles}
    cases = yaml.safe_load(JUDGE_CHECK.read_text(encoding="utf-8"))
    verdicts = await asyncio.gather(
        *(
            grade(
                judge,
                question=case["question"],
                answer=case["answer"],
                context=f"[{case['article']}]\n{texts[case['article']]}",
                reference="",
            )
            for case in cases
        )
    )
    mistakes = 0
    for right in (True, False):
        chosen = [(c, v) for c, v in zip(cases, verdicts, strict=True) if c["right"] is right]
        wrong = [(c, v) for c, v in chosen if (v.label == "GOOD") is not right]
        mistakes += len(wrong)
        print(
            f"{'correct' if right else 'wrong'} answers judged correctly: "
            f"{len(chosen) - len(wrong)} of {len(chosen)}"
        )
        for case, verdict in wrong:
            print(f"  {verdict.label}: {case['answer']} ({verdict.reason})")
    return mistakes


async def answer(
    question: Question, model: llm.LLM, retriever: HybridRetriever, judge: Complete
) -> Row:
    async with AgentSession(llm=model) as session:
        agent = create_agent(Settings(), retriever, completer(model), REWRITE_TIMEOUT)
        await session.start(agent, capture_run=True)
        await session.run(user_input=question.question)
        reply = spoken_by_agent(session.history)[-1]
    context = agent.latest_context()
    verdict = await grade(
        judge,
        question=question.question,
        answer=reply,
        context=context,
        reference=question.reference,
    )
    return {
        "kind": question.kind,
        "question": question.question,
        "answer": reply,
        "verdict": verdict.label,
        "reason": verdict.reason,
        "context": context,
    }


async def paced(jobs: list[Callable[[], Awaitable[Row]]]) -> list[Row]:
    async def start(position: int, job: Callable[[], Awaitable[Row]]) -> Row:
        await asyncio.sleep(position * SECONDS_BETWEEN_QUESTIONS)
        return await job()

    results = await asyncio.gather(
        *(start(i, job) for i, job in enumerate(jobs)), return_exceptions=True
    )
    failures = [result for result in results if isinstance(result, BaseException)]
    if failures:
        print(f"{len(failures)} questions got no result, first problem: {failures[0]!r}"[:300])
    return [result for result in results if not isinstance(result, BaseException)]


def report(rows: list[Row]) -> str:
    lines = [f"{'questions':14}{'n':>5}{'accepted':>10}{'95% interval':>14}  verdicts"]
    for kind, accepted in ACCEPTED.items():
        counts = Counter(row["verdict"] for row in rows if row["kind"] == kind)
        if total := counts.total():
            passed = sum(counts[verdict] for verdict in accepted)
            low, high = confidence_interval(passed, total)
            details = ", ".join(f"{verdict.lower()} {counts[verdict]}" for verdict in VERDICTS)
            lines.append(
                f"{kind:14}{total:5}{passed / total:10.0%}{low:8.0%} -{high:4.0%}  {details}"
            )
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-judge", action="store_true")
    parser.add_argument("--kind", action="append", choices=ACCEPTED)
    parser.add_argument("--limit", type=int, help="questions of each kind")
    parser.add_argument("--runs", type=int, default=1)
    options = parser.parse_args()

    settings = Settings()
    async with (
        inference.LLM(model=settings.llm_model) as model,
        inference.LLM(model=JUDGE_MODEL) as judge_model,
    ):
        judge = completer(judge_model)
        if options.check_judge:
            return await check_judge(judge)

        retriever = load_retriever(settings.kb_dir, settings.embedding_model)
        kinds = options.kind or list(ACCEPTED)
        questions = [q for kind in kinds for q in load_questions(kind)[: options.limit]]
        rows = []
        for run in range(1, options.runs + 1):
            jobs = [
                lambda question=question: answer(question, model, retriever, judge)
                for question in questions
            ]
            results = await paced(jobs)
            print(f"run {run}\n{report(results)}\n", flush=True)
            rows += [{"run": run, **row} for row in results]

    path = settings.runs_dir / "answers" / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"answers saved to {path}")
    return 0


if __name__ == "__main__":
    load_dotenv(".env.local")
    logging.disable(logging.WARNING)
    try:
        raise SystemExit(asyncio.run(main()))
    except APIError as error:
        raise SystemExit(describe_error(error) or str(error)) from None

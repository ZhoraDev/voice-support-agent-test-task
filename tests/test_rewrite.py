import asyncio

import pytest

from voice_agent.retrieval.rewrite import QueryRewriter


class Model:
    """Answers "title of <last line>" after a per-text delay."""

    def __init__(self, **delays: float) -> None:
        self.delays = delays
        self.prompts: list[str] = []

    async def __call__(self, system: str, user: str) -> str:
        self.prompts.append(user)
        last_line = user.splitlines()[-1].removeprefix("Customer: ")
        await asyncio.sleep(self.delays.get(last_line.split()[-1].strip("?.").lower(), 0))
        return f'"title of {last_line}"\n'


async def test_title_uses_the_conversation():
    model = Model()

    title = await QueryRewriter(model).rewrite("And my plan?", ["Customer: Domain refund?"])

    assert title == "title of And my plan?"
    assert model.prompts == ["Customer: Domain refund?\nCustomer: And my plan?"]


async def test_early_start_is_reused_when_only_punctuation_changes():
    model = Model()
    rewriter = QueryRewriter(model)

    rewriter.prime("can i get a refund", [])
    title = await rewriter.rewrite("Can I get a refund?", [])

    assert title == "title of can i get a refund"
    assert len(model.prompts) == 1


async def test_same_words_in_another_conversation_are_not_reused():
    model = Model()
    rewriter = QueryRewriter(model)

    rewriter.prime("what about that one", ["Customer: domains"])
    await rewriter.rewrite("What about that one?", ["Customer: plans"])

    assert model.prompts[-1] == "Customer: plans\nCustomer: What about that one?"


async def test_slow_rewrite_falls_back_to_the_previous_partial():
    rewriter = QueryRewriter(Model(domain=30), patience=0.01, timeout=5)

    rewriter.prime("how do I add a record to my", [])
    await asyncio.sleep(0)
    title = await asyncio.wait_for(rewriter.rewrite("How do I add a record to my domain?", []), 1)

    assert title == "title of how do I add a record to my"


async def test_partial_of_another_sentence_is_ignored():
    rewriter = QueryRewriter(Model(refund=30), patience=0.01, timeout=0.05)

    rewriter.prime("who won the match", [])
    await asyncio.sleep(0)

    assert await rewriter.rewrite("Can I get a refund?", []) is None


async def test_very_short_partials_do_not_call_the_model():
    model = Model()

    QueryRewriter(model).prime("can I", [])
    await asyncio.sleep(0)

    assert model.prompts == []


@pytest.mark.parametrize("failure", [ConnectionError("down"), TimeoutError()])
async def test_model_failure_means_no_title(failure):
    async def broken(system, user):
        raise failure

    assert await QueryRewriter(broken).rewrite("Can I get a refund?", []) is None


async def test_unused_rewrites_are_cancelled():
    model = Model(refund=30)
    rewriter = QueryRewriter(model)
    before = asyncio.all_tasks()

    rewriter.prime("can I get a refund", [])
    await rewriter.rewrite("Can I get a domain?", [])
    await asyncio.sleep(0)

    assert asyncio.all_tasks() == before

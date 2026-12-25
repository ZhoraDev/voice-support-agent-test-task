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


async def test_slow_rewrite_is_replaced_by_the_previous_question():
    rewriter = QueryRewriter(Model(plan=30), timeout=0.01)
    history = ["Customer: Can I get a refund for a domain?", "Agent: No.", "Agent: Sorry."]

    title = await rewriter.rewrite("And for my plan?", history)

    assert title == "Can I get a refund for a domain? And for my plan?"


async def test_slow_rewrite_of_the_first_question_leaves_the_question_alone():
    rewriter = QueryRewriter(Model(refund=30), timeout=0.01)

    assert await rewriter.rewrite("Can I get a refund?", ["Agent: Hi, how can I help?"]) is None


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

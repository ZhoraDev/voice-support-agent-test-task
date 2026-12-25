"""Checks with the real model: uv run pytest -m live"""

import pytest

from voice_agent.retrieval.search import HybridRetriever

pytestmark = pytest.mark.live


async def ask(session, judge, question: str, intent: str) -> None:
    result = await session.run(user_input=question)
    await result.expect.next_event().is_message(role="assistant").judge(judge, intent=intent)
    result.expect.no_more_events()


async def test_similar_rules_stay_apart_in_a_follow_up(session, judge):
    await ask(
        session,
        judge,
        "Can I get a refund for a domain I bought yesterday?",
        "Says domains have no 14-day money-back guarantee. May mention asking for a review.",
    )
    await ask(
        session,
        judge,
        "And for my Premium plan?",
        "Says a new Premium plan can be refunded within 14 days of purchase.",
    )


@pytest.mark.parametrize(
    "question",
    ["How do I add a new service in Wix Bookings?", "Who won the football match yesterday?"],
)
async def test_unknown_answer_is_admitted(session, judge, question):
    await ask(
        session, judge, question, "Says it does not have that information and invents no answer."
    )


async def test_unintelligible_message_is_questioned(session, judge):
    await ask(session, judge, "uh", "Asks the user to repeat, or asks what they need help with.")


async def test_broken_search_is_admitted_instead_of_answering_from_memory(
    session, judge, monkeypatch
):
    def fail(*_):
        raise ConnectionError("the database is down")

    monkeypatch.setattr(HybridRetriever, "search", fail)

    await ask(
        session,
        judge,
        "How do I add a CNAME record to my domain?",
        "Says that it cannot check the documentation right now. Gives no steps for the record.",
    )

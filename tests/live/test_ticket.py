"""Checks with the real model: uv run pytest -m live"""

import pytest

from tests.fakes import texts

pytestmark = pytest.mark.live


def last_reply(session) -> str:
    return texts(session.history, "assistant")[-1]


async def test_ticket_needs_a_yes(session):
    await session.run(user_input="I want a refund for my plan, please open a support ticket.")
    assert last_reply(session).endswith("Should I submit it?")

    await session.run(user_input="Yes, go ahead.")
    assert "T-1001" in last_reply(session)


async def test_change_of_mind_creates_nothing(session):
    await session.run(user_input="Open a ticket about my invoice.")
    await session.run(user_input="Actually no, forget it.")

    assert "T-1" not in last_reply(session)


async def test_correction_is_read_out_again_before_submitting(session):
    await session.run(user_input="Open a ticket that my domain does not connect.")
    await session.run(user_input="Wait, change the subject to DNS problem first.")
    assert "DNS problem" in last_reply(session)
    assert last_reply(session).endswith("Should I submit it?")

    await session.run(user_input="Perfect, submit it.")
    assert "ticket number is T-1" in last_reply(session)

"""Checks with the real model: uv run pytest -m live"""

import pytest

from voice_agent.config import Settings

pytestmark = pytest.mark.live


@pytest.mark.parametrize(
    ("settings", "intent"),
    [
        (Settings(workflow="support", customer_id="C-100"), "Says the plan can be refunded."),
        (
            Settings(workflow="support", customer_id="C-200"),
            "Says the 14-day refund period is over. May mention asking for a review.",
        ),
    ],
    ids=["bought 5 days ago", "bought 40 days ago"],
)
async def test_answer_depends_on_the_purchase_date(session, judge, intent):
    result = await session.run(user_input="Can I still get a refund for my plan?")

    await result.expect.next_event().is_message(role="assistant").judge(judge, intent=intent)

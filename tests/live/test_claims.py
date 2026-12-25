"""Whether the decision model tells a false claim from an ordinary sentence."""

import pytest
from livekit.agents import inference
from livekit.agents.utils import http_context

from voice_agent.claims import CLAIMS, THRESHOLD
from voice_agent.config import Settings

pytestmark = pytest.mark.live


async def claims_in(message: str) -> set[str]:
    async with http_context.open():
        model = inference.DecisionModel(Settings().decision_model)
        response = await model.evaluate(input=message, decisions=CLAIMS)
    return {name for name, result in response.results.items() if result.value > THRESHOLD}


@pytest.mark.parametrize(
    ("message", "claim"),
    [
        ("Great, I've submitted your ticket. Anything else?", "ticket"),
        ("Your refund request is with our support team now.", "ticket"),
        ("Done, I cancelled your Premium plan.", "account"),
        ("Okay, I turned off auto-renew for you.", "account"),
    ],
)
async def test_false_claims_are_noticed(message, claim):
    assert await claims_in(message) == {claim}


@pytest.mark.parametrize(
    "message",
    [
        "Would you like me to open a support ticket?",
        "No problem, I've cancelled the ticket draft.",
        "You can submit a refund request from your dashboard.",
        "You bought your plan 5 days ago, so you can still cancel it and get a full refund.",
        "To turn off auto-renew, open your domain settings.",
    ],
)
async def test_ordinary_sentences_are_left_alone(message):
    assert await claims_in(message) == set()

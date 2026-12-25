import asyncio

import pytest
from livekit.agents import AgentSession

from tests.fakes import ClaimSpotter, ScriptedLLM, texts
from voice_agent.assembly import create_agent
from voice_agent.claims import NO_ACCOUNT_ACCESS, correct_false_claims
from voice_agent.config import Settings
from voice_agent.tools.tickets import NO_TICKET

DRAFT = ("draft_ticket", {"subject": "Refund", "description": "I cancelled your plan."})
SUBMIT = ("submit_ticket", {"draft_id": "D-1"})
READ_OUT = "The ticket says: Refund. I cancelled your plan. Should I submit it?"


class NoArticles:
    def search(self, question, rewritten):
        return []


@pytest.fixture
def agent():
    async def no_title(system, user):
        return ""

    return create_agent(Settings(), NoArticles(), no_title)


@pytest.fixture
def spotter():
    return ClaimSpotter(ticket="ticket is submitted", account="cancelled your plan")


async def talk(agent, spotter, replies, lines) -> list[str]:
    """Run a conversation, let every check finish and return what the agent said."""
    async with AgentSession(llm=ScriptedLLM(*replies)) as session:
        correct_false_claims(session, agent.tickets, spotter)
        await session.start(agent, capture_run=True)
        for line in lines:
            await session.run(user_input=line)
            await asyncio.sleep(0.05)
        said = texts(session.history, "assistant")
        assert spotter.checked == said
        return said


async def test_ticket_that_does_not_exist_is_denied(agent, spotter):
    said = await talk(agent, spotter, ["Sure, your ticket is submitted."], ["Open a ticket"])

    assert said[-2:] == ["Sure, your ticket is submitted.", NO_TICKET]


async def test_draft_announced_as_submitted_is_read_out_again_and_can_be_confirmed(agent, spotter):
    said = await talk(
        agent,
        spotter,
        [DRAFT, "Great, your ticket is submitted.", SUBMIT],
        ["Open a ticket", "Yes", "Yes, submit it"],
    )

    assert said[-2] == f"It is not submitted yet. {READ_OUT}"
    assert said[-1] == "Done, your ticket is submitted. The ticket number is T-1001."


async def test_ticket_that_exists_may_be_mentioned(agent, spotter):
    reply = "Yes, your ticket is submitted."
    said = await talk(agent, spotter, [DRAFT, SUBMIT, reply], ["Open a ticket", "Yes", "Is it?"])

    assert said[-1] == reply


async def test_change_to_the_account_is_denied(agent, spotter):
    said = await talk(agent, spotter, ["Okay, I cancelled your plan."], ["Cancel my plan"])

    assert said[-1] == NO_ACCOUNT_ACCESS


async def test_words_spoken_by_code_are_never_corrected(agent, spotter):
    said = await talk(agent, spotter, [DRAFT], ["Open a ticket"])

    assert said[-1] == READ_OUT

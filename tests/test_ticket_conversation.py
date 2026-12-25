import pytest
from livekit.agents import AgentSession

from tests.fakes import ScriptedLLM, texts
from voice_agent.assembly import create_agent
from voice_agent.config import Settings

DRAFT = ("draft_ticket", {"subject": "Refund request", "description": "Bought 5 days ago."})
SUBMIT = ("submit_ticket", {"draft_id": "D-1"})
MODEL_SPOKE = "The model said this."


class NoArticles:
    def __init__(self) -> None:
        self.searches = 0

    def search(self, question, rewritten):
        self.searches += 1
        return []


@pytest.fixture
def articles():
    return NoArticles()


@pytest.fixture
def agent(articles):
    async def no_title(system, user):
        return ""

    return create_agent(Settings(), articles, no_title)


def said(session) -> list[str]:
    return texts(session.history, "assistant")


async def test_ticket_is_read_out_confirmed_and_announced_by_code(agent):
    llm = ScriptedLLM(DRAFT, SUBMIT, MODEL_SPOKE)
    async with AgentSession(llm=llm) as session:
        await session.start(agent, capture_run=True)
        await session.run(user_input="Open a ticket for a refund")
        assert said(session)[-1].endswith("Bought 5 days ago. Should I submit it?")

        await session.run(user_input="Yes, go ahead")
        assert said(session)[-1] == "Done, your ticket is submitted. The ticket number is T-1001."
    assert len(llm.requests) == 2


async def test_model_later_sees_what_happened_to_the_ticket(agent):
    llm = ScriptedLLM(DRAFT, SUBMIT, MODEL_SPOKE)
    async with AgentSession(llm=llm) as session:
        await session.start(agent, capture_run=True)
        await session.run(user_input="Open a ticket for a refund")
        await session.run(user_input="Yes, go ahead")
        await session.run(user_input="Thanks")

    outputs = [
        item.output for item in llm.requests[-1].items if item.type == "function_call_output"
    ]
    assert "waiting for the user to confirm" in outputs[0]
    assert "T-1001" in outputs[1]


async def test_yes_over_an_interrupted_read_back_creates_nothing(agent):
    async with AgentSession(llm=ScriptedLLM(DRAFT, SUBMIT)) as session:
        await session.start(agent, capture_run=True)
        await session.run(user_input="Open a ticket for a refund")
        for item in session.history.items:
            if item.type == "message" and item.role == "assistant":
                item.interrupted = True
        await session.run(user_input="Yes yes")

        assert said(session)[-1].startswith("It is not submitted yet. The ticket says:")


async def test_yes_after_a_read_out_that_was_never_spoken_creates_nothing(agent):
    async with AgentSession(llm=ScriptedLLM(DRAFT, SUBMIT)) as session:
        await session.start(agent, capture_run=True)
        await session.run(user_input="Open a ticket for a refund")
        # What history looks like when speech synthesis fails before the first sound.
        chat_ctx = session.history.copy()
        chat_ctx.items = [item for item in chat_ctx.items if "ticket says" not in str(item)]
        session.history.items[:] = chat_ctx.items
        await agent.update_chat_ctx(chat_ctx)
        await session.run(user_input="Yes")

        assert said(session)[-1].startswith("It is not submitted yet. The ticket says:")


async def test_unknown_draft_is_left_to_the_model_without_a_second_search(agent, articles):
    async with AgentSession(llm=ScriptedLLM(SUBMIT, MODEL_SPOKE)) as session:
        await session.start(agent, capture_run=True)
        await session.run(user_input="Submit it")

        assert said(session)[-1] == MODEL_SPOKE
        assert articles.searches == 1

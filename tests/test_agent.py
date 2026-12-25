import asyncio
import threading

import pytest
from livekit.agents import AgentSession, UserInputTranscribedEvent, UserStateChangedEvent

from tests.fakes import KeywordEmbedder, ScriptedLLM, context_before_question, texts
from voice_agent.agent import GREETING, NOT_HEARD, SupportAgent
from voice_agent.assembly import create_agent
from voice_agent.config import Settings
from voice_agent.retrieval.chunks import Article, split_articles
from voice_agent.retrieval.search import HybridRetriever
from voice_agent.retrieval.vectors import ArrayStore

ARTICLES = [
    Article("domain", "https://example.com/domain", "Domain Refunds", "Domains are final sale."),
    Article("plan", "https://example.com/plan", "Plan Refunds", "Plans: refund within 14 days."),
]


class Rewrites:
    """Records what the rewriter was asked and returns the last line as the title."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def __call__(self, system: str, user: str) -> str:
        self.prompts.append(user)
        return user.splitlines()[-1]


@pytest.fixture
def rewrites():
    return Rewrites()


@pytest.fixture
def make_agent(rewrites):
    def make(retriever=None, complete=rewrites, **options) -> SupportAgent:
        if retriever is None:
            embedder = KeywordEmbedder("domain", "plan", "refund")
            chunks = split_articles(ARTICLES)
            vectors = embedder.embed_documents([chunk.text for chunk in chunks])
            store = ArrayStore(ARTICLES, chunks, vectors)
            retriever = HybridRetriever(ARTICLES, store, embedder)
        return create_agent(Settings(), retriever, complete, **options)

    return make


async def test_agent_speaks_first_without_calling_the_model(make_agent):
    llm = ScriptedLLM()
    async with AgentSession(llm=llm) as session:
        result = await session.start(make_agent(), capture_run=True)

        result.expect.next_event().is_agent_handoff(new_agent_type=SupportAgent)
        result.expect.next_event().is_message(role="assistant")
        result.expect.no_more_events()
    assert llm.requests == []


async def test_model_gets_documentation_that_history_does_not_keep(make_agent):
    llm = ScriptedLLM("No, domains are final.", "You're welcome.")
    async with AgentSession(llm=llm) as session:
        await session.start(make_agent(), capture_run=True)
        await session.run(user_input="Can I get a refund for my domain?")
        await session.run(user_input="Thanks for the help")

        assert "Domains are final sale." in context_before_question(llm.requests[0])
        assert not any("final sale" in text for text in texts(session.history, "system"))
    assert "Can I get a refund for my domain?" in texts(llm.requests[1], "user")


async def test_graph_timings_are_available_after_a_reply(make_agent):
    agent = make_agent()
    assert agent.node_timings() == {}

    async with AgentSession(llm=ScriptedLLM("No.")) as session:
        await session.start(agent, capture_run=True)
        await session.run(user_input="Can I get a refund for my domain?")

    assert list(agent.node_timings()) == ["rewrite", "retrieve"]


async def test_follow_up_is_rewritten_with_the_conversation(make_agent, rewrites):
    async with AgentSession(llm=ScriptedLLM("No, that is final.", "Yes, 14 days.")) as session:
        await session.start(make_agent(), capture_run=True)
        await session.run(user_input="Can I get a refund for my domain?")
        await session.run(user_input="And for my plan?")

    assert rewrites.prompts[-1].splitlines()[-3:] == [
        "Customer: Can I get a refund for my domain?",
        "Agent: No, that is final.",
        "Customer: And for my plan?",
    ]


async def test_messages_split_by_a_pause_are_answered_together(make_agent, rewrites):
    llm = ScriptedLLM("Yes, within 14 days.")
    async with AgentSession(llm=llm) as session:
        agent = make_agent()
        await session.start(agent, capture_run=True)
        chat_ctx = session.history.copy()
        chat_ctx.add_message(role="user", content="Not my domain, my plan.")
        await agent.update_chat_ctx(chat_ctx)
        await session.run(user_input="Can I get a refund?")

    assert texts(llm.requests[0], "user") == ["Not my domain, my plan. Can I get a refund?"]
    assert rewrites.prompts[-1].endswith("Customer: Not my domain, my plan. Can I get a refund?")


async def test_partial_transcript_starts_the_rewrite_early(make_agent, rewrites):
    async with AgentSession(llm=ScriptedLLM("Yes.")) as session:
        await session.start(make_agent(), capture_run=True)
        session.emit(
            "user_input_transcribed",
            UserInputTranscribedEvent(transcript="can I get a refund", is_final=False),
        )
        await asyncio.sleep(0.01)
        assert len(rewrites.prompts) == 1

        await session.run(user_input="Can I get a refund?")
    assert len(rewrites.prompts) == 1


async def test_early_rewrite_covers_a_question_with_a_pause(make_agent, rewrites):
    async with AgentSession(llm=ScriptedLLM("Yes.", "You're welcome.")) as session:
        await session.start(make_agent(), capture_run=True)
        for text, is_final in (
            ("I want to cancel my plan.", True),
            ("Can I get my money", False),
            ("Can I get my money back?", True),
        ):
            session.emit(
                "user_input_transcribed",
                UserInputTranscribedEvent(transcript=text, is_final=is_final),
            )
        await asyncio.sleep(0.01)
        early = len(rewrites.prompts)
        whole = "I want to cancel my plan. Can I get my money back?"
        assert rewrites.prompts[-1].endswith(f"Customer: {whole}")

        await session.run(user_input=whole)
        assert len(rewrites.prompts) == early

        session.emit(
            "user_input_transcribed",
            UserInputTranscribedEvent(transcript="Thanks for the help", is_final=False),
        )
        await asyncio.sleep(0.01)
        assert rewrites.prompts[-1].endswith("Customer: Thanks for the help")


async def test_caller_who_was_never_heard_is_told_so(make_agent):
    silence = UserStateChangedEvent(old_state="listening", new_state="away")
    async with AgentSession(llm=ScriptedLLM("Sure.")) as session:
        await session.start(make_agent(), capture_run=True)
        session.emit("user_state_changed", silence)
        await asyncio.sleep(0.05)
        assert texts(session.history, "assistant") == [GREETING, NOT_HEARD]

        await session.run(user_input="Can I get a refund?")
        session.emit("user_state_changed", silence)
        await asyncio.sleep(0.05)
        assert texts(session.history, "assistant").count(NOT_HEARD) == 1


async def test_search_does_not_block_the_audio(make_agent):
    threads = []

    class SlowRetriever:
        def search(self, question, rewritten):
            threads.append(threading.current_thread())
            return []

    async with AgentSession(llm=ScriptedLLM("Sorry.")) as session:
        await session.start(make_agent(SlowRetriever()), capture_run=True)
        await session.run(user_input="Can I get a refund?")

    assert threads != [threading.main_thread()]


async def test_slow_rewrite_does_not_cost_the_documentation(make_agent, rewrites):
    async def hung(system, user):
        await asyncio.sleep(60)

    llm = ScriptedLLM("No, that is final.")
    async with AgentSession(llm=llm) as session:
        await session.start(make_agent(complete=hung, rewrite_timeout=60), capture_run=True)
        await asyncio.wait_for(session.run(user_input="Can I get a refund for my domain?"), 5)

    assert "Domains are final sale." in context_before_question(llm.requests[0])


async def test_search_failure_is_admitted_instead_of_ending_the_call(make_agent):
    class BrokenRetriever:
        def search(self, question, rewritten):
            raise OSError("index is gone")

    llm = ScriptedLLM("Sorry, I can't look that up right now.")
    async with AgentSession(llm=llm) as session:
        await session.start(make_agent(BrokenRetriever()), capture_run=True)
        result = await session.run(user_input="Can I get a refund?")
        result.expect.contains_message(role="assistant")

    context = context_before_question(llm.requests[0])
    assert "could not be checked: retrieve" in context
    assert "Do not answer from memory" in context

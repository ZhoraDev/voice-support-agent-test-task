from livekit.agents import AgentSession

from tests.fakes import ScriptedLLM, texts
from voice_agent.agent import SupportAgent


async def test_agent_speaks_first_without_calling_the_model():
    llm = ScriptedLLM()
    async with AgentSession(llm=llm) as session:
        result = await session.start(SupportAgent(), capture_run=True)

        result.expect.next_event().is_agent_handoff(new_agent_type=SupportAgent)
        result.expect.next_event().is_message(role="assistant")
        result.expect.no_more_events()
    assert llm.requests == []


async def test_second_turn_sees_the_first():
    llm = ScriptedLLM("Sure, what happened?", "Got it.")
    async with AgentSession(llm=llm) as session:
        await session.start(SupportAgent())
        await session.run(user_input="My domain is not connected")
        await session.run(user_input="It started on Monday")

    assert texts(llm.requests[1], "user") == ["My domain is not connected", "It started on Monday"]
    assert "Sure, what happened?" in texts(llm.requests[1], "assistant")

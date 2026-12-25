import pytest

from tests.fakes import ScriptedLLM, texts
from voice_agent.assembly import completer, create_agent
from voice_agent.config import Settings


async def test_completer_sends_both_texts_and_returns_the_reply():
    model = ScriptedLLM("Refund Policy")

    assert await completer(model)("Write a title.", "Customer: refund?") == "Refund Policy"
    assert texts(model.requests[0], "system") == ["Write a title."]
    assert texts(model.requests[0], "user") == ["Customer: refund?"]


def test_unknown_workflow_stops_the_agent():
    with pytest.raises(FileNotFoundError, match="nope"):
        create_agent(Settings(workflow="nope"), retriever=None, complete=None)

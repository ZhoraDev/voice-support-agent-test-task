import pytest
from livekit.agents import ChatContext
from livekit.agents.llm import FunctionCall, FunctionCallOutput

from tests.fakes import texts
from voice_agent.conversation import heard_and_answered, insert_context, last_utterance


def chat(*messages: tuple[str, str]) -> ChatContext:
    chat_ctx = ChatContext.empty()
    for role, content in messages:
        chat_ctx.add_message(role=role, content=content)
    return chat_ctx


def test_a_pause_in_the_middle_does_not_split_the_question():
    chat_ctx = chat(
        ("assistant", "How can I help?"),
        ("user", "I'd like to cancel my domain."),
        ("user", "No wait, my Premium plan."),
        ("user", "Can I get my money back?"),
    )

    utterance = last_utterance(chat_ctx)

    assert utterance.text == (
        "I'd like to cancel my domain. No wait, my Premium plan. Can I get my money back?"
    )
    assert utterance.history == ["Agent: How can I help?"]


def test_tool_calls_do_not_end_the_question():
    chat_ctx = chat(("user", "Open a ticket"))
    chat_ctx.items.append(FunctionCall(call_id="1", name="draft_ticket", arguments="{}"))
    chat_ctx.items.append(
        FunctionCallOutput(call_id="1", name="draft_ticket", output="ok", is_error=False)
    )

    assert last_utterance(chat_ctx).text == "Open a ticket"


def test_no_question_before_the_user_speaks():
    assert last_utterance(chat(("assistant", "How can I help?"))) is None


def test_context_goes_right_before_the_question_in_a_copy():
    chat_ctx = chat(
        ("system", "rules"), ("assistant", "Hi"), ("user", "My plan."), ("user", "Refund?")
    )
    chat_ctx.items.append(FunctionCall(call_id="1", name="lookup", arguments="{}"))

    prepared = insert_context(chat_ctx, last_utterance(chat_ctx), "documentation")

    assert [getattr(item, "text_content", item.type) for item in prepared.items] == [
        "rules",
        "Hi",
        "documentation",
        "My plan. Refund?",
        "function_call",
    ]
    assert texts(chat_ctx, "user") == ["My plan.", "Refund?"]
    assert "documentation" not in texts(chat_ctx, "system")


def test_message_after_a_tool_call_is_a_new_question():
    chat_ctx = chat(("user", "Open a ticket"))
    chat_ctx.items.append(FunctionCall(call_id="1", name="draft_ticket", arguments="{}"))
    chat_ctx.items.append(
        FunctionCallOutput(call_id="1", name="draft_ticket", output="ok", is_error=False)
    )
    chat_ctx.add_message(role="user", content="Yes yes")

    utterance = last_utterance(chat_ctx)

    assert utterance.text == "Yes yes"
    assert utterance.history == ["Customer: Open a ticket"]


READ_OUT = "The ticket says: Refund. Should I submit it?"


@pytest.mark.parametrize(
    ("messages", "interrupted", "expected"),
    [
        ([("assistant", READ_OUT), ("user", "Yes")], False, True),
        ([("assistant", f"It is not submitted yet. {READ_OUT}"), ("user", "Yes")], False, True),
        ([("assistant", READ_OUT), ("user", "Hm"), ("user", "Yes")], False, True),
        ([("assistant", READ_OUT), ("user", "Yes")], True, False),
        ([("assistant", READ_OUT)], False, False),
        ([("assistant", "Hi, how can I help?"), ("user", "Yes")], False, False),
        ([("assistant", "The ticket says: Ref"), ("user", "Yes")], False, False),
    ],
    ids=["heard", "heard again", "pause", "cut off", "no answer", "never spoken", "partly spoken"],
)
def test_line_counts_as_answered_only_if_it_was_heard(messages, interrupted, expected):
    chat_ctx = chat(*messages)
    chat_ctx.items[0].interrupted = interrupted

    assert heard_and_answered(chat_ctx, READ_OUT) is expected

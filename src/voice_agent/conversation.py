from dataclasses import dataclass

from livekit.agents import ChatContext

_SPEAKERS = {"user": "Customer", "assistant": "Agent"}


@dataclass(frozen=True)
class Utterance:
    start: int
    text: str
    history: list[str]


def last_utterance(chat_ctx: ChatContext) -> Utterance | None:
    """Return everything the user said since the last reply.

    A caller who pauses mid-thought produces several user messages in a row; together they are
    one question.
    """
    spoken = [
        (index, item)
        for index, item in enumerate(chat_ctx.items)
        if item.type == "message" and item.role in _SPEAKERS and item.text_content
    ]
    while spoken and spoken[-1][1].role != "user":
        spoken.pop()
    if not spoken:
        return None
    first = len(spoken)
    while first > 0 and spoken[first - 1][1].role == "user":
        first -= 1
    return Utterance(
        start=spoken[first][0],
        text=" ".join(item.text_content for _, item in spoken[first:]),
        history=[f"{_SPEAKERS[item.role]}: {item.text_content}" for _, item in spoken[:first]],
    )


def insert_context(chat_ctx: ChatContext, utterance: Utterance, context: str) -> ChatContext:
    """Return a copy where the question is one message with the context right before it."""
    prepared = ChatContext(chat_ctx.items[: utterance.start])
    prepared.add_message(role="system", content=context)
    prepared.add_message(role="user", content=utterance.text)
    prepared.items += [
        item
        for item in chat_ctx.items[utterance.start :]
        if not (item.type == "message" and item.role == "user")
    ]
    return prepared

from dataclasses import dataclass

from livekit.agents import ChatContext
from livekit.agents.llm import ChatItem

_SPEAKERS = {"user": "Customer", "assistant": "Agent"}


@dataclass(frozen=True)
class Utterance:
    start: int
    text: str
    history: list[str]


def last_utterance(chat_ctx: ChatContext) -> Utterance | None:
    """Return everything the user said since the agent last replied or acted.

    A caller who pauses mid-thought produces several user messages in a row; together they are
    one question.
    """
    items = chat_ctx.items
    said = [index for index, item in enumerate(items) if _is_spoken(item, "user")]
    if not said:
        return None
    start = said[-1]
    for index in range(start - 1, -1, -1):
        if _is_spoken(items[index], "user"):
            start = index
        elif _is_spoken(items[index], "assistant") or items[index].type == "function_call":
            break
    return Utterance(
        start=start,
        text=" ".join(items[index].text_content for index in said if index >= start),
        history=[
            f"{speaker}: {item.text_content}"
            for item in items[:start]
            for role, speaker in _SPEAKERS.items()
            if _is_spoken(item, role)
        ],
    )


def _is_spoken(item: ChatItem, role: str) -> bool:
    return item.type == "message" and item.role == role and bool(item.text_content)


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


def heard_and_answered(chat_ctx: ChatContext, line: str) -> bool:
    """Tell whether the agent spoke this line to the end and the user said something after it.

    A line that was cut off is marked as interrupted; one that never made a sound is not in the
    history at all.
    """
    heard = False
    for item in chat_ctx.items:
        if _is_spoken(item, "assistant") and line in item.text_content and not item.interrupted:
            heard = True
        elif heard and _is_spoken(item, "user"):
            return True
    return False


def spoken_by_agent(chat_ctx: ChatContext) -> list[str]:
    return [item.text_content for item in chat_ctx.items if _is_spoken(item, "assistant")]

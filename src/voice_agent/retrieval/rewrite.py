import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Sequence

logger = logging.getLogger(__name__)

PROMPT = """\
You see a phone conversation with a customer. Write the title of the Wix Help Center article that \
would answer the customer's LAST message, using the conversation to resolve what it refers to. \
Be specific about the product (site plan, domain, business email, billing) and the action. \
Reply with the title only."""

HISTORY_LINES = 4
MIN_WORDS = 3
MIN_PARTIAL_SHARE = 0.75

Complete = Callable[[str, str], Awaitable[str]]
Key = tuple[tuple[str, ...], tuple[str, ...]]


class QueryRewriter:
    """Turns what a caller said into a help article title, which matches the articles better.

    `prime` starts on partial transcripts, so the title is often ready when the turn ends.
    If it is not ready after `patience` seconds, the title of a nearly complete partial is used.
    """

    def __init__(self, complete: Complete, *, patience: float = 0.1, timeout: float = 0.35) -> None:
        self._complete = complete
        self._patience = patience
        self._timeout = timeout
        self._tasks: dict[Key, asyncio.Task[str | None]] = {}

    def prime(self, text: str, history: Sequence[str]) -> None:
        key = _key(text, history)
        if len(key[0]) >= MIN_WORDS and key not in self._tasks:
            self._tasks[key] = asyncio.create_task(self._ask(text, history))

    async def rewrite(self, text: str, history: Sequence[str]) -> str | None:
        key = _key(text, history)
        partials, self._tasks = self._tasks, {}
        task = partials.pop(key, None) or asyncio.create_task(self._ask(text, history))
        try:
            if await _finished(task, self._patience):
                return task.result()
            if title := _nearest_title(partials, key):
                return title
            if await _finished(task, self._timeout - self._patience):
                return task.result()
            logger.info("no rewritten query in time, searching by the question alone")
            return None
        finally:
            for unused in (task, *partials.values()):
                unused.cancel()

    async def _ask(self, text: str, history: Sequence[str]) -> str | None:
        prompt = "\n".join([*history[-HISTORY_LINES:], f"Customer: {text}"])
        try:
            answer = await self._complete(PROMPT, prompt)
        except Exception:
            logger.warning("query rewriting failed", exc_info=True)
            return None
        return answer.strip().strip('"') or None


def _key(text: str, history: Sequence[str]) -> Key:
    return tuple(re.findall(r"\w+", text.lower())), tuple(history)


async def _finished(task: asyncio.Task, seconds: float) -> bool:
    done, _ = await asyncio.wait({task}, timeout=seconds)
    return bool(done)


def _nearest_title(partials: dict[Key, asyncio.Task[str | None]], key: Key) -> str | None:
    words, history = key
    for (partial, partial_history), task in reversed(partials.items()):
        is_same_sentence = (
            partial_history == history
            and words[: len(partial)] == partial
            and len(partial) >= MIN_PARTIAL_SHARE * len(words)
        )
        if is_same_sentence and task.done() and task.result():
            return task.result()
    return None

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

CUSTOMER = "Customer: "
HISTORY_LINES = 4
MIN_WORDS = 3

Complete = Callable[[str, str], Awaitable[str]]
Key = tuple[tuple[str, ...], tuple[str, ...]]


class QueryRewriter:
    """Turns what a caller said into a help article title, which matches the articles better.

    `prime` starts on partial transcripts, so the title is often ready when the turn ends.
    If it is not ready within `timeout` seconds, the previous question stands in for it.
    """

    def __init__(self, complete: Complete, timeout: float = 0.25) -> None:
        self._complete = complete
        self._timeout = timeout
        self._tasks: dict[Key, asyncio.Task[str | None]] = {}

    def prime(self, text: str, history: Sequence[str]) -> None:
        key = _key(text, history)
        if len(key[0]) >= MIN_WORDS and key not in self._tasks:
            self._tasks[key] = asyncio.create_task(self._ask(text, history))

    async def rewrite(self, text: str, history: Sequence[str]) -> str | None:
        key = _key(text, history)
        started, self._tasks = self._tasks, {}
        task = started.pop(key, None) or asyncio.create_task(self._ask(text, history))
        try:
            await asyncio.wait({task}, timeout=self._timeout)
            title = task.result() if task.done() else None
            return title or _with_previous_question(text, history)
        finally:
            for unused in (task, *started.values()):
                unused.cancel()

    async def _ask(self, text: str, history: Sequence[str]) -> str | None:
        prompt = "\n".join([*history[-HISTORY_LINES:], CUSTOMER + text])
        try:
            answer = await self._complete(PROMPT, prompt)
        except Exception:
            logger.warning("query rewriting failed", exc_info=True)
            return None
        return answer.strip().strip('"') or None


def _key(text: str, history: Sequence[str]) -> Key:
    return tuple(re.findall(r"\w+", text.lower())), tuple(history)


def _with_previous_question(text: str, history: Sequence[str]) -> str | None:
    questions = [line for line in history if line.startswith(CUSTOMER)]
    return f"{questions[-1].removeprefix(CUSTOMER)} {text}" if questions else None

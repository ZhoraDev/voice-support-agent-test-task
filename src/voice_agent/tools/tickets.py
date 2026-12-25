import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from voice_agent.tools.registry import Tool, ToolFailure, ToolResult

logger = logging.getLogger(__name__)

NO_TICKET = "To be clear, no ticket has been submitted. Should I prepare one?"


@dataclass
class Draft:
    id: str
    subject: str
    description: str
    ticket_id: str | None = None

    def read_out(self) -> str:
        return f"The ticket says: {self.subject}. {self.description} Should I submit it?"

    def reminder(self) -> str:
        return f"It is not submitted yet. {self.read_out()}"


async def create_demo_ticket(draft: Draft) -> str:
    """Stand-in for a ticket system; the draft id would be its idempotency key."""
    await asyncio.sleep(0.15)
    return f"T-{1000 + int(draft.id.removeprefix('D-'))}"


class TicketDesk:
    """Creates a ticket only after the user heard the draft and answered.

    The model decides whether the answer means yes. Code checks that there was an answer and
    speaks the outcome of every call, because the model was seen announcing a refused ticket.
    """

    def __init__(
        self,
        heard_and_answered: Callable[[str], bool],
        create: Callable[[Draft], Awaitable[str]] = create_demo_ticket,
    ) -> None:
        self._heard_and_answered = heard_and_answered
        self._create = create
        self._drafts: dict[str, Draft] = {}
        self._submitting = asyncio.Lock()

    async def draft_ticket(self, subject: str, description: str) -> ToolResult:
        draft = Draft(
            id=f"D-{len(self._drafts) + 1}",
            subject=subject.strip().rstrip("."),
            description=description.strip(),
        )
        self._drafts[draft.id] = draft
        return ToolResult(
            {"draft_id": draft.id, "status": "not submitted, waiting for the user to confirm"},
            say=draft.read_out(),
        )

    async def submit_ticket(self, draft_id: str) -> ToolResult:
        draft = self._drafts.get(draft_id)
        if draft is None:
            raise ToolFailure("there is no such draft; call draft_ticket first")
        async with self._submitting:
            if draft.ticket_id is None:
                newest = next(reversed(self._drafts))
                if draft.id != newest:
                    raise ToolFailure(f"{draft.id} was replaced by {newest}")
                if not self._heard_and_answered(draft.read_out()):
                    return ToolResult({"submitted": False}, say=draft.reminder())
                try:
                    async with asyncio.timeout(4):
                        draft.ticket_id = await self._create(draft)
                except Exception:
                    logger.exception("creating a ticket failed")
                    return ToolResult(
                        {"submitted": False},
                        say="The ticket system isn't responding, so I can't confirm the ticket. "
                        "Should I try again?",
                    )
        return ToolResult(
            {"submitted": True, "ticket_id": draft.ticket_id},
            say=f"Done, your ticket is submitted. The ticket number is {draft.ticket_id}.",
        )

    def denial(self) -> str | None:
        """What to say if the model announces a ticket now, or None if that would be true."""
        if not self._drafts:
            return NO_TICKET
        newest = next(reversed(self._drafts.values()))
        if newest.ticket_id or self._submitting.locked():
            return None
        return newest.reminder()

    def tools(self) -> list[Tool]:
        return [
            Tool(
                "draft_ticket",
                "Prepare a support ticket when the user wants one or wants a person to follow up. "
                "The draft is read out to the user, who is asked to confirm it.",
                {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string", "description": "A few words"},
                        "description": {
                            "type": "string",
                            "description": "One or two spoken sentences with the relevant facts",
                        },
                    },
                    "required": ["subject", "description"],
                },
                self.draft_ticket,
                writes=True,
            ),
            Tool(
                "submit_ticket",
                "Submit a drafted ticket after the user agreed to it in a later message.",
                {
                    "type": "object",
                    "properties": {"draft_id": {"type": "string"}},
                    "required": ["draft_id"],
                },
                self.submit_ticket,
                writes=True,
            ),
        ]

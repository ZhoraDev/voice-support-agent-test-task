import asyncio

import pytest

from voice_agent.tools.registry import ToolFailure, ToolRegistry
from voice_agent.tools.tickets import TicketDesk

DRAFT = {"subject": "Refund request", "description": "Premium plan, bought 5 days ago."}


class Caller:
    """Knows which read-outs the caller heard to the end and answered."""

    def __init__(self) -> None:
        self.answered: set[str] = set()

    def heard(self, read_out: str) -> None:
        self.answered.add(read_out)


@pytest.fixture
def caller():
    return Caller()


@pytest.fixture
def created():
    return []


@pytest.fixture
def make_desk(caller, created):
    def make(create=None) -> ToolRegistry:
        async def store(draft) -> str:
            await asyncio.sleep(0)
            created.append(draft.subject)
            return f"T-{1000 + len(created)}"

        desk = TicketDesk(caller.answered.__contains__, create or store)
        return ToolRegistry(desk.tools())

    return make


async def draft(registry, **changes) -> tuple[str, str]:
    result = await registry.call("draft_ticket", {**DRAFT, **changes})
    return result.data["draft_id"], result.say


async def submit(registry, draft_id):
    return await registry.call("submit_ticket", {"draft_id": draft_id})


async def test_draft_is_read_out_and_nothing_is_created(make_desk, created):
    _, read_out = await draft(make_desk())

    assert read_out == (
        "The ticket says: Refund request. Premium plan, bought 5 days ago. Should I submit it?"
    )
    assert created == []


async def test_confirmed_draft_becomes_one_ticket(make_desk, caller, created):
    registry = make_desk()
    draft_id, read_out = await draft(registry)
    caller.heard(read_out)

    result = await submit(registry, draft_id)

    assert result.data == {"submitted": True, "ticket_id": "T-1001"}
    assert "T-1001" in result.say
    assert created == ["Refund request"]


async def test_draft_that_was_not_heard_is_read_out_again(make_desk, caller, created):
    registry = make_desk()
    draft_id, read_out = await draft(registry)

    refused = await submit(registry, draft_id)
    assert refused.data == {"submitted": False}
    assert refused.say == f"It is not submitted yet. {read_out}"
    assert created == []

    caller.heard(read_out)
    assert (await submit(registry, draft_id)).data["submitted"] is True


async def test_replaced_draft_cannot_be_submitted(make_desk, caller, created):
    registry = make_desk()
    old, old_read_out = await draft(registry)
    new, new_read_out = await draft(registry, subject="DNS problem")
    caller.heard(old_read_out)
    caller.heard(new_read_out)

    with pytest.raises(ToolFailure, match=f"replaced by {new}"):
        await submit(registry, old)
    await submit(registry, new)

    assert created == ["DNS problem"]


async def test_parallel_and_repeated_submits_create_one_ticket(make_desk, caller, created):
    registry = make_desk()
    draft_id, read_out = await draft(registry)
    caller.heard(read_out)

    first, second = await asyncio.gather(submit(registry, draft_id), submit(registry, draft_id))
    await draft(registry, subject="Another one")
    third = await submit(registry, draft_id)

    assert first.data == second.data == third.data
    assert len(created) == 1


async def test_failed_creation_is_admitted_and_can_be_retried(make_desk, caller):
    attempts = []

    async def flaky(draft) -> str:
        attempts.append(draft.id)
        if len(attempts) == 1:
            raise ConnectionError("down")
        return "T-7"

    registry = make_desk(flaky)
    draft_id, read_out = await draft(registry)
    caller.heard(read_out)

    failed = await submit(registry, draft_id)
    retried = await submit(registry, draft_id)

    assert failed.data == {"submitted": False}
    assert "isn't responding" in failed.say
    assert retried.data["ticket_id"] == "T-7"
    assert attempts[0] == attempts[1]


async def test_unknown_draft_is_an_error(make_desk):
    with pytest.raises(ToolFailure, match="draft_ticket"):
        await submit(make_desk(), "D-9")

import asyncio

import pytest

from voice_agent.tools.registry import ToolFailure, ToolRegistry
from voice_agent.tools.tickets import TicketDesk

DRAFT = {"subject": "Refund request", "description": "Premium plan, bought 5 days ago."}


class Call:
    """What the desk needs to know about the conversation."""

    turn = 1
    heard = True


@pytest.fixture
def call():
    return Call()


@pytest.fixture
def created():
    return []


@pytest.fixture
def make_desk(call, created):
    def make(create=None) -> ToolRegistry:
        async def store(draft) -> str:
            await asyncio.sleep(0)
            created.append(draft.subject)
            return f"T-{1000 + len(created)}"

        desk = TicketDesk(lambda: call.turn, lambda: call.heard, create or store)
        return ToolRegistry(desk.tools())

    return make


async def draft(registry) -> str:
    return (await registry.call("draft_ticket", DRAFT)).data["draft_id"]


async def test_draft_is_read_out_and_nothing_is_created(make_desk, created):
    result = await make_desk().call("draft_ticket", DRAFT)

    assert result.say == (
        "The ticket says: Refund request. Premium plan, bought 5 days ago. Should I submit it?"
    )
    assert created == []


async def test_confirmed_draft_becomes_one_ticket(make_desk, call, created):
    registry = make_desk()
    draft_id = await draft(registry)
    call.turn = 2

    result = await registry.call("submit_ticket", {"draft_id": draft_id})

    assert result.data == {"submitted": True, "ticket_id": "T-1001"}
    assert "T-1001" in result.say
    assert created == ["Refund request"]


async def test_submit_without_a_new_user_message_is_refused(make_desk, created):
    registry = make_desk()

    result = await registry.call("submit_ticket", {"draft_id": await draft(registry)})

    assert result.data == {"submitted": False}
    assert result.say.startswith("It is not submitted yet.")
    assert created == []


async def test_interrupted_read_back_does_not_count_as_confirmed(make_desk, call, created):
    registry = make_desk()
    draft_id = await draft(registry)
    call.turn, call.heard = 2, False

    refused = await registry.call("submit_ticket", {"draft_id": draft_id})
    call.turn, call.heard = 3, True
    accepted = await registry.call("submit_ticket", {"draft_id": draft_id})

    assert "Premium plan, bought 5 days ago" in refused.say
    assert accepted.data["submitted"] is True
    assert len(created) == 1


async def test_parallel_and_repeated_submits_create_one_ticket(make_desk, call, created):
    registry = make_desk()
    draft_id = await draft(registry)
    call.turn = 2

    first, second = await asyncio.gather(
        *(registry.call("submit_ticket", {"draft_id": draft_id}) for _ in range(2))
    )
    third = await registry.call("submit_ticket", {"draft_id": draft_id})

    assert first.data == second.data == third.data
    assert len(created) == 1


async def test_failed_creation_is_admitted_and_can_be_retried(make_desk, call):
    attempts = []

    async def flaky(draft) -> str:
        attempts.append(draft.id)
        if len(attempts) == 1:
            raise ConnectionError("down")
        return "T-7"

    registry = make_desk(flaky)
    draft_id = await draft(registry)
    call.turn = 2

    failed = await registry.call("submit_ticket", {"draft_id": draft_id})
    retried = await registry.call("submit_ticket", {"draft_id": draft_id})

    assert failed.data == {"submitted": False}
    assert "isn't responding" in failed.say
    assert retried.data["ticket_id"] == "T-7"
    assert attempts[0] == attempts[1]


async def test_unknown_draft_is_an_error(make_desk):
    with pytest.raises(ToolFailure, match="draft_ticket"):
        await make_desk().call("submit_ticket", {"draft_id": "D-9"})

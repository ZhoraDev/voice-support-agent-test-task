import pytest
from livekit.agents import APIStatusError

from voice_agent.errors import describe_error


@pytest.mark.parametrize(
    ("status", "expected"),
    [(429, "credits or rate limit"), (401, "LIVEKIT_API_KEY")],
)
def test_account_problems_are_explained(status, expected):
    message = describe_error(APIStatusError("rejected", status_code=status))

    assert expected in message


@pytest.mark.parametrize(
    "error", [APIStatusError("server error", status_code=500), RuntimeError("boom")]
)
def test_other_errors_are_left_to_the_sdk(error):
    assert describe_error(error) is None

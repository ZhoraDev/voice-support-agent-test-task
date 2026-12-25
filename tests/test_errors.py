import pytest
from livekit.agents import APIStatusError

from voice_agent.errors import describe_error


@pytest.mark.parametrize(
    ("status", "expected"),
    [(429, "credits"), (401, "LIVEKIT_API_KEY")],
)
def test_account_problems_are_explained(status, expected):
    message = describe_error(APIStatusError("rejected", status_code=status))

    assert expected in message


@pytest.mark.parametrize(
    "body", ["MaxConcurrentGatewayLLMRpm exceeded", "TTS concurrent connection limit reached"]
)
def test_short_term_limit_is_not_reported_as_spent_credits(body):
    message = describe_error(APIStatusError("rejected", status_code=429, body=body))

    assert "wait a minute" in message
    assert "credits" not in message


@pytest.mark.parametrize(
    "error", [APIStatusError("server error", status_code=500), RuntimeError("boom")]
)
def test_other_errors_are_left_to_the_sdk(error):
    assert describe_error(error) is None

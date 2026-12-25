import pytest
from livekit.agents import APIConnectionError, APIStatusError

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


def test_cause_is_found_behind_the_error_raised_after_retries():
    quota = "LLM token credit quota exceeded, category: MaxGatewayCredits, remaining_limit: 0"
    after_retries = APIConnectionError("failed after 4 attempts")
    after_retries.__cause__ = APIStatusError("Error code: 429", status_code=429, body=quota)

    assert "credits" in describe_error(after_retries)


@pytest.mark.parametrize(
    "error", [APIStatusError("server error", status_code=500), RuntimeError("boom")]
)
def test_other_errors_are_left_to_the_sdk(error):
    assert describe_error(error) is None

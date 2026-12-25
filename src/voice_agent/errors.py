from livekit.agents import APIStatusError

_BAD_CREDENTIALS = (
    "LiveKit rejected the credentials (HTTP 401). Check LIVEKIT_API_KEY and "
    "LIVEKIT_API_SECRET in .env.local."
)
_NO_CREDITS = (
    "LiveKit Inference credits are used up (HTTP 429). Check usage in the "
    "LiveKit Cloud dashboard; free credits reset on the first day of the month."
)
_TOO_MANY_REQUESTS = "LiveKit Inference rate limit reached (HTTP 429): wait a minute and try again."


def describe_error(error: BaseException | None) -> str | None:
    """Explain account problems, also when the SDK reports them as a failed connection."""
    while error is not None and not isinstance(error, APIStatusError):
        error = error.__cause__
    if error is None:
        return None
    if error.status_code == 401:
        return _BAD_CREDENTIALS
    if error.status_code == 429:
        is_short_term = "concurrent" in f"{error.message} {error.body}".lower()
        return _TOO_MANY_REQUESTS if is_short_term else _NO_CREDITS
    return None

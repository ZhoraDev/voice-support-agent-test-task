from livekit.agents import APIStatusError

_EXPLANATIONS = {
    401: "LiveKit rejected the credentials (HTTP 401). Check LIVEKIT_API_KEY and "
    "LIVEKIT_API_SECRET in .env.local.",
    429: "LiveKit Inference credits or rate limit exceeded (HTTP 429). Check usage in the "
    "LiveKit Cloud dashboard; free credits reset on the first day of the month.",
}


def describe_error(error: BaseException) -> str | None:
    if isinstance(error, APIStatusError):
        return _EXPLANATIONS.get(error.status_code)
    return None

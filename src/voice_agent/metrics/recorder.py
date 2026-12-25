import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from livekit.agents import (
    AgentSession,
    ConversationItemAddedEvent,
    SessionUsageUpdatedEvent,
    llm,
)
from livekit.agents.inference import OverlappingSpeechEvent
from livekit.agents.llm import ChatMessage
from livekit.agents.metrics import (
    LLMModelUsage,
    ModelUsage,
    ModelUsageCollector,
    STTModelUsage,
    TTSModelUsage,
)

_USER_METRICS = ("transcription_delay", "end_of_turn_delay")
_REPLY_METRICS = ("llm_node_ttft", "llm_node_ttfs", "tts_node_ttfb")

# LiveKit Inference prices in USD, December 2026.
_LLM_PRICES = {  # per million input, cached input and output tokens
    "google/gemma-4-31b-it": (0.40, 0.20, 1.20),
    "openai/gpt-6-luna": (0.10, 0.01, 0.50),
}
_TTS_PRICES = {"fishaudio/s3-pro": 15.0}  # per million characters
_STT_PRICES = {  # per minute
    "assemblyai/assemblyai-stt-3-7-realtime-agent": 0.0075,
    "deepgram/nova-3": 0.0048,
}


class TurnRecorder:
    """Appends one JSON line per spoken turn, so latency can be explained stage by stage."""

    def __init__(self, path: Path, node_timings: Callable[[], dict[str, float]]) -> None:
        self._path = path
        self._node_timings = node_timings
        self._user: dict[str, Any] = {}
        self._session_usage: list[ModelUsage] = []
        self._other_usage = ModelUsageCollector()

    def include(self, model: llm.LLM) -> None:
        """Add the cost of a model that is used outside the session."""
        model.on("metrics_collected", self._other_usage.collect)

    def attach(self, session: AgentSession) -> None:
        @session.on("conversation_item_added")
        def on_item(event: ConversationItemAddedEvent) -> None:
            if isinstance(event.item, ChatMessage):
                self.on_message(event.item)

        @session.on("overlapping_speech")
        def on_overlap(event: OverlappingSpeechEvent) -> None:
            if event.is_interruption:
                self._write(kind="interruption", detection_delay=event.detection_delay)

        @session.on("session_usage_updated")
        def on_usage(event: SessionUsageUpdatedEvent) -> None:
            self._session_usage = event.usage.model_usage

    def on_message(self, message: ChatMessage) -> None:
        if message.role == "user":
            self._user = dict(message.metrics)
        elif message.role == "assistant":
            user, self._user = self._user, {}
            # Measured from timestamps because lines spoken by code carry no latency of their own.
            if "stopped_speaking_at" in user and "started_speaking_at" in message.metrics:
                self._write(
                    kind="turn",
                    response=message.metrics["started_speaking_at"] - user["stopped_speaking_at"],
                    **{name: user[name] for name in _USER_METRICS if name in user},
                    **{
                        name: message.metrics[name]
                        for name in _REPLY_METRICS
                        if name in message.metrics
                    },
                    nodes=self._node_timings(),
                    # Cost of the call so far: a call can end without a closing event.
                    cost_usd=estimate_cost([*self._session_usage, *self._other_usage.flatten()]),
                )

    def _write(self, **row: Any) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")


def estimate_cost(usage: Iterable[ModelUsage]) -> float | None:
    """Price one call in USD, or return None when a model has no known price."""
    total = 0.0
    for item in usage:
        try:
            match item:
                case LLMModelUsage():
                    fresh, cached, output = _LLM_PRICES[item.model]
                    total += (item.input_tokens - item.input_cached_tokens) * fresh / 1e6
                    total += item.input_cached_tokens * cached / 1e6
                    total += item.output_tokens * output / 1e6
                case TTSModelUsage():
                    total += item.characters_count * _TTS_PRICES[item.model] / 1e6
                case STTModelUsage():
                    total += item.audio_duration / 60 * _STT_PRICES[item.model]
        except KeyError:
            return None
    return total

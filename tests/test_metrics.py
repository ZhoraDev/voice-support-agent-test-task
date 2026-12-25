import json

import pytest
from livekit.agents import AgentSession, ConversationItemAddedEvent, SessionUsageUpdatedEvent
from livekit.agents.inference import OverlappingSpeechEvent
from livekit.agents.llm import ChatMessage
from livekit.agents.metrics import (
    AgentSessionUsage,
    LLMMetrics,
    LLMModelUsage,
    STTModelUsage,
    TTSModelUsage,
)
from livekit.agents.metrics.base import Metadata

from tests.fakes import ScriptedLLM
from voice_agent.metrics.recorder import TurnRecorder, estimate_cost
from voice_agent.metrics.report import load_rows, render, summarize

USER = {"stopped_speaking_at": 10.0, "transcription_delay": 0.3, "end_of_turn_delay": 0.4}
REPLY = {
    "started_speaking_at": 11.1,
    "llm_node_ttft": 0.35,
    "llm_node_ttfs": 0.45,
    "tts_node_ttfb": 0.2,
}
USAGE = AgentSessionUsage(
    model_usage=[
        LLMModelUsage(
            provider="livekit",
            model="google/gemma-4-31b-it",
            input_tokens=1_000_000,
            input_cached_tokens=500_000,
            output_tokens=100_000,
        ),
        TTSModelUsage(provider="livekit", model="fishaudio/s3-pro", characters_count=100_000),
        STTModelUsage(
            provider="livekit",
            model="assemblyai/assemblyai-stt-3-7-realtime-agent",
            audio_duration=600,
        ),
    ]
)


def message(role: str, **metrics) -> ChatMessage:
    return ChatMessage(role=role, content=["text"], metrics=metrics)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "runs" / "call.jsonl"


@pytest.fixture
def recorder(path):
    return TurnRecorder(path, node_timings=lambda: {"rewrite": 0.05, "retrieve": 0.03})


def test_turn_joins_the_user_and_agent_sides(recorder, path):
    recorder.on_message(message("user", **USER))
    recorder.on_message(message("assistant", **REPLY))

    [row] = load_rows(path.parent)
    assert row["kind"] == "turn"
    assert row["response"] == pytest.approx(1.1)
    assert row["end_of_turn_delay"] == 0.4
    assert row["nodes"] == {"rewrite": 0.05, "retrieve": 0.03}


def test_only_the_first_reply_to_the_user_is_a_turn(recorder, path):
    recorder.on_message(message("assistant", **REPLY))
    recorder.on_message(message("user", **USER))
    recorder.on_message(message("assistant", **REPLY))
    recorder.on_message(message("assistant", **REPLY))

    assert len(load_rows(path.parent)) == 1


def test_text_turns_have_no_latency_to_record(recorder, path):
    recorder.on_message(message("user"))
    recorder.on_message(message("assistant", llm_node_ttft=0.3))

    assert not path.exists()


async def test_session_events_are_recorded(recorder, path):
    session = AgentSession()
    recorder.attach(session)

    session.emit("session_usage_updated", SessionUsageUpdatedEvent(usage=USAGE))
    session.emit("overlapping_speech", OverlappingSpeechEvent(detection_delay=0.1))
    session.emit(
        "overlapping_speech", OverlappingSpeechEvent(is_interruption=True, detection_delay=0.26)
    )
    for item in (message("user", **USER), message("assistant", **REPLY)):
        session.emit("conversation_item_added", ConversationItemAddedEvent(item=item))

    interruption, turn = load_rows(path.parent)
    assert (interruption["kind"], interruption["detection_delay"]) == ("interruption", 0.26)
    assert turn["cost_usd"] == pytest.approx(0.30 + 0.12 + 1.5 + 0.075)


async def test_cost_includes_the_model_that_rewrites_questions(recorder, path):
    rewriter = ScriptedLLM()
    recorder.include(rewriter)
    rewriter.emit(
        "metrics_collected",
        LLMMetrics(
            label="",
            request_id="",
            timestamp=0,
            duration=0,
            ttft=0,
            cancelled=False,
            completion_tokens=0,
            prompt_tokens=1_000_000,
            prompt_cached_tokens=0,
            total_tokens=1_000_000,
            tokens_per_second=0,
            metadata=Metadata(model_name="google/gemma-4-31b-it", model_provider="livekit"),
        ),
    )
    recorder.on_message(message("user", **USER))
    recorder.on_message(message("assistant", **REPLY))

    [turn] = load_rows(path.parent)
    assert turn["cost_usd"] == pytest.approx(0.40)


def test_model_without_a_known_price_is_reported_as_unknown():
    usage = AgentSessionUsage(
        model_usage=[TTSModelUsage(provider="livekit", model="new/voice", characters_count=5)]
    )

    assert estimate_cost(usage.model_usage) is None


def test_report_separates_the_graph_from_the_model():
    turn = {"kind": "turn", "response": 1.1, **USER, **REPLY}
    turn["nodes"] = {"rewrite": 0.05, "retrieve": 0.1}

    summary = summarize([turn, {**turn, "response": 1.3}])

    assert summary["end of speech to first sound"] == pytest.approx((2, 1.2, 1.29))
    assert summary["  workflow graph"][1] == pytest.approx(0.15)
    assert summary["  model, first token"][1] == pytest.approx(0.2)
    assert summary["  rest of the first sentence"][1] == pytest.approx(0.1)


def test_report_lists_interruptions_and_cost():
    text = render(
        [
            {"kind": "interruption", "detection_delay": 0.26},
            {"kind": "turn", "call": "a", "cost_usd": 0.01},
            {"kind": "turn", "call": "a", "cost_usd": 0.04},
            {"kind": "turn", "call": "b", "cost_usd": 0.02},
            {"kind": "turn", "call": "c", "cost_usd": 0.01},
            {"kind": "turn", "call": "c", "cost_usd": None},
        ]
    )

    assert "interruption detected" in text and "0.26" in text
    assert "$0.030 per call on average, 2 calls, 1 with an unknown price" in text


def test_report_reads_every_call_in_the_folder(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps({"kind": "turn"}) + "\n")

    assert [row["call"] for row in load_rows(tmp_path)] == ["a", "b"]

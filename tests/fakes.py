import asyncio
import json
import uuid
from typing import Any

import numpy as np
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    llm,
)

HANG = object()
FAIL = object()


class ScriptedLLM(llm.LLM):
    """Replies with fixed lines and records every request the session sends.

    A (tool, arguments) pair calls a tool, HANG never answers, FAIL raises a connection error.
    """

    def __init__(self, *replies: str | object) -> None:
        super().__init__()
        self._replies = iter(replies)
        self.requests: list[llm.ChatContext] = []

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **_: Any,
    ) -> llm.LLMStream:
        self.requests.append(chat_ctx.copy())
        return _ScriptedStream(
            self,
            reply=next(self._replies),
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
        )


class _ScriptedStream(llm.LLMStream):
    def __init__(self, owner: ScriptedLLM, *, reply: str | object, **kwargs: Any) -> None:
        super().__init__(owner, **kwargs)
        self._reply = reply

    async def _run(self) -> None:
        if self._reply is HANG:
            await asyncio.sleep(3600)
        if self._reply is FAIL:
            raise APIConnectionError("provider is down")
        delta = llm.ChoiceDelta(role="assistant")
        if isinstance(self._reply, tuple):
            name, arguments = self._reply
            call = llm.FunctionToolCall(
                name=name, arguments=json.dumps(arguments), call_id=uuid.uuid4().hex
            )
            delta.tool_calls = [call]
        else:
            delta.content = self._reply
        self._event_ch.send_nowait(llm.ChatChunk(id="scripted", delta=delta))


class ClaimSpotter(llm.DecisionModel):
    """Reports a claim with certainty when the message contains the phrase given for it."""

    def __init__(self, **phrases: str) -> None:
        super().__init__(capabilities=llm.DecisionCapabilities(decision_kinds=["probability"]))
        self._phrases = phrases
        self.checked: list[str] = []

    async def _evaluate_impl(self, *, input: str, decisions, **_: Any) -> llm.DecisionResponse:
        self.checked.append(input)
        found = {name: self._phrases.get(name, "\0") in input for name in decisions}
        return llm.DecisionResponse(
            results={name: llm.ProbabilityResult(value=float(hit)) for name, hit in found.items()}
        )


def texts(chat_ctx: llm.ChatContext, role: str) -> list[str]:
    return [
        item.text_content or ""
        for item in chat_ctx.items
        if item.type == "message" and item.role == role
    ]


class KeywordEmbedder:
    """Deterministic stand-in for the embedding model: one dimension per keyword."""

    def __init__(self, *keywords: str) -> None:
        self._keywords = keywords

    def embed_query(self, text: str) -> np.ndarray:
        found = [float(keyword in text.lower()) for keyword in self._keywords]
        vector = np.array([*found, 0.1], dtype=np.float32)
        return vector / np.linalg.norm(vector)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed_query(text) for text in texts])


def context_before_question(chat_ctx: llm.ChatContext) -> str:
    last_user = max(
        i for i, item in enumerate(chat_ctx.items) if item.type == "message" and item.role == "user"
    )
    context = chat_ctx.items[last_user - 1]
    assert context.type == "message" and context.role == "system"
    return context.text_content or ""

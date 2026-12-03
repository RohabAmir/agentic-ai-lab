"""A thin LLM layer.

Everything in the lab talks to models through the small ``LLM`` protocol below, so
that every component can be unit-tested offline with ``ScriptedLLM`` and run for
real with ``ClaudeLLM``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

DEFAULT_MODEL = "claude-opus-5-5"

T = TypeVar("T", bound=BaseModel)


@dataclass
class StreamEvent:
    """One event from ``stream_chat``.

    * ``text``     - ``data`` is the next piece of answer text
    * ``fallback`` - ``data`` is the model that took over after a mid-stream decline; text
      already streamed stays valid and the new model continues from it
    * ``done``     - ``data`` is the final ``LLMResponse``
    """

    type: str
    data: Any = None


class LLMRefusal(RuntimeError):
    """Raised when the model declines a request (stop_reason == "refusal")."""


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]
    type: str = "tool_use"


@dataclass
class LLMResponse:
    """Provider-neutral view of one model turn.

    ``raw_content`` is what must be appended to the conversation as the assistant
    turn. For Claude it is the SDK's own content list (thinking blocks included),
    which has to be passed back unchanged.
    """

    content: list[Any]
    stop_reason: str
    raw_content: list[Any] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if getattr(b, "type", None) == "text")

    @property
    def tool_calls(self) -> list[Any]:
        return [b for b in self.content if getattr(b, "type", None) == "tool_use"]


class LLM(Protocol):
    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int = 16000,
    ) -> LLMResponse: ...

    def parse(
        self,
        messages: Sequence[dict[str, Any]],
        schema: type[T],
        *,
        system: str | None = None,
    ) -> T: ...


class ClaudeLLM:
    """Claude via the official Anthropic SDK.

    Uses server-side refusal fallbacks so a declined request is retried on a
    fallback model inside the same call.
    """

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", client: Any = None):
        import anthropic

        self.model = model
        self.effort = effort
        self.client = client or anthropic.Anthropic()

    def _kwargs(self, messages, system, tools, max_tokens) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": list(messages),
            "output_config": {"effort": self.effort},
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = list(tools)
        return kwargs

    def chat(self, messages, *, system=None, tools=None, max_tokens=16000) -> LLMResponse:
        response = self.client.beta.messages.create(**self._kwargs(messages, system, tools, max_tokens))
        if response.stop_reason == "refusal":
            raise LLMRefusal(getattr(response.stop_details, "explanation", None) or "refused")
        return LLMResponse(
            content=list(response.content),
            stop_reason=response.stop_reason,
            raw_content=list(response.content),
        )

    def stream_chat(self, messages, *, system=None, max_tokens=16000) -> Iterator[StreamEvent]:
        """Stream text as it is generated.

        Raises ``LLMRefusal`` *after* any partial text if the whole fallback chain declined:
        the caller must then discard what it already showed. A mid-stream decline that a
        fallback model rescues is not an error; it arrives as a ``fallback`` event."""
        kwargs = self._kwargs(messages, system, None, max_tokens)
        with self.client.beta.messages.stream(**kwargs) as stream:
            for event in stream:
                if event.type == "content_block_start" and event.content_block.type == "fallback":
                    to = getattr(event.content_block, "to", None)
                    yield StreamEvent("fallback", getattr(to, "model", None))
                elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                    yield StreamEvent("text", event.delta.text)
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            raise LLMRefusal(getattr(final.stop_details, "explanation", None) or "refused")
        content = list(final.content)
        yield StreamEvent(
            "done", LLMResponse(content=content, stop_reason=final.stop_reason, raw_content=content)
        )

    def parse(self, messages, schema, *, system=None):
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 16000,
            "messages": list(messages),
            "output_format": schema,
        }
        if system:
            kwargs["system"] = system
        response = self.client.messages.parse(**kwargs)
        if response.stop_reason == "refusal":
            raise LLMRefusal("refused")
        return response.parsed_output


Responder = Callable[[Sequence[dict[str, Any]], str | None], LLMResponse]


class ScriptedLLM:
    """Deterministic fake LLM for tests and offline demos.

    Give it a list of responses (consumed in order) or a callable that decides
    the next response from the conversation so far. Every call is recorded.
    """

    def __init__(
        self,
        script: Sequence[LLMResponse | str] | Responder | None = None,
        parsed: Sequence[BaseModel] | Callable[[Sequence[dict[str, Any]]], BaseModel] | None = None,
    ):
        self._script = script
        self._index = 0
        self._parsed = parsed
        self._parsed_index = 0
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, *, system=None, tools=None, max_tokens=16000) -> LLMResponse:
        self.calls.append({"messages": list(messages), "system": system, "tools": tools})
        if callable(self._script):
            return self._script(messages, system)
        if self._script is None or self._index >= len(self._script):
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        item = self._script[self._index]
        self._index += 1
        return text_response(item) if isinstance(item, str) else item

    def stream_chat(self, messages, *, system=None, max_tokens=16000) -> Iterator[StreamEvent]:
        yield from stream_from_chat(self, messages, system=system, max_tokens=max_tokens)

    def parse(self, messages, schema, *, system=None):
        self.calls.append({"messages": list(messages), "system": system, "schema": schema})
        if callable(self._parsed):
            return self._parsed(messages)
        if self._parsed is None or self._parsed_index >= len(self._parsed):
            raise AssertionError("ScriptedLLM ran out of parsed responses")
        item = self._parsed[self._parsed_index]
        self._parsed_index += 1
        return item


def text_response(text: str) -> LLMResponse:
    blocks = [TextBlock(text)]
    return LLMResponse(content=blocks, stop_reason="end_turn", raw_content=blocks)


def tool_response(*calls: tuple[str, str, dict[str, Any]], text: str = "") -> LLMResponse:
    """Build a response that requests tool calls: ``(id, name, input)`` tuples."""
    blocks: list[Any] = [TextBlock(text)] if text else []
    blocks += [ToolUseBlock(id=i, name=n, input=a) for i, n, a in calls]
    return LLMResponse(content=blocks, stop_reason="tool_use", raw_content=blocks)


def stream_from_chat(llm: LLM, messages, *, system=None, max_tokens=16000) -> Iterator[StreamEvent]:
    """Fake a stream from a non-streaming ``chat``: one ``text`` event per word.

    Lets offline and test models drive the same streaming code paths as Claude."""
    response = llm.chat(messages, system=system, max_tokens=max_tokens)
    words = response.text.split(" ")
    for i, word in enumerate(words):
        yield StreamEvent("text", word if i == len(words) - 1 else word + " ")
    yield StreamEvent("done", response)


def stream_chat(llm: LLM, messages, *, system=None, max_tokens=16000) -> Iterator[StreamEvent]:
    """Stream from any LLM: native streaming when it has it, word-chunked ``chat`` otherwise."""
    native = getattr(llm, "stream_chat", None)
    if native is not None:
        return native(messages, system=system, max_tokens=max_tokens)
    return stream_from_chat(llm, messages, system=system, max_tokens=max_tokens)

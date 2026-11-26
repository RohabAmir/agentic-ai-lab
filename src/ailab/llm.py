"""A thin LLM layer.

Everything in the lab talks to models through the small ``LLM`` protocol below, so
that every component can be unit-tested offline with ``ScriptedLLM`` and run for
real with ``ClaudeLLM``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

DEFAULT_MODEL = "claude-opus-5-5"

T = TypeVar("T", bound=BaseModel)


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

    def chat(self, messages, *, system=None, tools=None, max_tokens=16000) -> LLMResponse:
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
        response = self.client.beta.messages.create(**kwargs)
        if response.stop_reason == "refusal":
            raise LLMRefusal(getattr(response.stop_details, "explanation", None) or "refused")
        return LLMResponse(
            content=list(response.content),
            stop_reason=response.stop_reason,
            raw_content=list(response.content),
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

"""A no-API-key stand-in LLM so the service runs and demos end to end offline.

It is deliberately simple and honest about it:

* ``chat`` answers extractively: it quotes the first sentence of the top-ranked source
  and cites it as [1]. No generation, so it cannot hallucinate, but it cannot
  synthesise across sources either.
* ``parse`` only supports ``TriageDecision`` and fills it with keyword rules.

Set ``ANTHROPIC_API_KEY`` to use Claude instead.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from ailab.automations.triage import TriageDecision
from ailab.llm import LLMResponse, text_response

_SOURCE = re.compile(r"\[1\] \(from [^)]*\)\n(.+?)(?:\n\n\[\d+\]|\n\nQuestion:)", re.S)
_SENTENCE = re.compile(r"(?<=[.!?])\s")

_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("billing", ("refund", "charge", "invoice", "billing", "payment", "card", "price", "vat")),
    ("bug", ("error", "crash", "bug", "broken", "500", "fails", "not working")),
    ("account", ("login", "log in", "password", "locked", "sso", "2fa", "account")),
    ("how_to", ("how do", "how to", "where", "can i", "enable")),
]


class OfflineLLM:
    name = "offline-extractive"

    def chat(
        self, messages: Sequence[dict[str, Any]], *, system=None, tools=None, max_tokens=16000
    ) -> LLMResponse:
        prompt = messages[-1]["content"] if messages else ""
        match = _SOURCE.search(prompt if isinstance(prompt, str) else "")
        if not match:
            return text_response("I don't know - no source covers this.")
        body = " ".join(line for line in match.group(1).splitlines() if not line.startswith("#")).strip()
        first = _SENTENCE.split(body, maxsplit=1)[0] if body else ""
        return text_response(f"{first} [1]" if first else "I don't know - no source covers this.")

    def parse(self, messages: Sequence[dict[str, Any]], schema: type[BaseModel], *, system=None):
        if schema is not TriageDecision:
            raise NotImplementedError(f"offline mode cannot produce {schema.__name__}")
        text = str(messages[-1]["content"]).lower()
        category = next((cat for cat, words in _RULES if any(w in text for w in words)), "other")
        urgent = any(w in text for w in ("urgent", "asap", "outage", "down", "locked out", "nobody can"))
        priority = "urgent" if urgent else "high" if category == "bug" else "medium"
        first_line = str(messages[-1]["content"]).split("\n", 1)[0].removeprefix("Subject: ")
        return TriageDecision(
            category=category,
            priority=priority,
            confidence=0.7 if category != "other" else 0.4,
            summary=first_line[:80],
        )

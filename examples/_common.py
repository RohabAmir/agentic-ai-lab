"""Shared helper: use real Claude when credentials exist, otherwise run offline."""

from __future__ import annotations

import os
import sys

from ailab.llm import LLM, ClaudeLLM, ScriptedLLM


def get_llm(offline_script=None, parsed=None) -> LLM:
    offline = "--offline" in sys.argv or not (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    )
    if offline:
        print("(offline mode: using a scripted fake LLM - set ANTHROPIC_API_KEY to use Claude)\n")
        return ScriptedLLM(offline_script, parsed=parsed)
    return ClaudeLLM()

import json
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from ailab.api import Settings, create_app
from ailab.api.offline import OfflineLLM
from ailab.llm import ClaudeLLM, LLMRefusal, ScriptedLLM, StreamEvent, stream_chat, text_response
from ailab.rag import HashingEmbedder, RAGPipeline

# --- a fake Anthropic client that replays stream events --------------------------------


def text_delta(text):
    return NS(type="content_block_delta", delta=NS(type="text_delta", text=text))


def block_start(kind, **fields):
    return NS(type="content_block_start", content_block=NS(type=kind, **fields))


class FakeStream:
    def __init__(self, events, final):
        self.events, self.final, self.closed = events, final, False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def __iter__(self):
        return iter(self.events)

    def get_final_message(self):
        return self.final


class FakeClient:
    def __init__(self, events, final):
        self.stream_obj = FakeStream(events, final)
        self.kwargs = None
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **kwargs):
        self.kwargs = kwargs
        return self.stream_obj


def final_message(text, stop_reason="end_turn"):
    content = [NS(type="text", text=text)] if text else []
    return NS(content=content, stop_reason=stop_reason, stop_details=NS(explanation="policy"))


def test_claude_stream_yields_text_fallback_and_done():
    events = [
        block_start("text"),
        text_delta("Refunds take "),
        block_start("fallback", to=NS(model="claude-opus-4-8")),
        text_delta("14 days [1]."),
        NS(type="message_stop"),
    ]
    client = FakeClient(events, final_message("Refunds take 14 days [1]."))
    out = list(ClaudeLLM(client=client).stream_chat([{"role": "user", "content": "q"}], system="sys"))
    assert [(e.type, e.data) for e in out[:-1]] == [
        ("text", "Refunds take "),
        ("fallback", "claude-opus-4-8"),
        ("text", "14 days [1]."),
    ]
    assert out[-1].type == "done" and out[-1].data.text == "Refunds take 14 days [1]."
    assert client.kwargs["fallbacks"] == "default" and client.kwargs["system"] == "sys"
    assert client.stream_obj.closed


def test_claude_stream_raises_refusal_after_partial_text():
    client = FakeClient([text_delta("Partial ")], final_message("Partial ", stop_reason="refusal"))
    received = []
    with pytest.raises(LLMRefusal, match="policy"):
        for event in ClaudeLLM(client=client).stream_chat([{"role": "user", "content": "q"}]):
            received.append(event)
    assert [e.type for e in received] == ["text"]


def test_stream_chat_falls_back_to_word_chunks():
    llm = ScriptedLLM(["one two three"])
    events = list(stream_chat(llm, [{"role": "user", "content": "q"}]))
    assert [e.data for e in events if e.type == "text"] == ["one ", "two ", "three"]
    assert events[-1].type == "done"

    class ChatOnly:
        def chat(self, messages, *, system=None, tools=None, max_tokens=16000):
            return text_response("a b")

    assert "".join(e.data for e in stream_chat(ChatOnly(), []) if e.type == "text") == "a b"


def test_pipeline_stream_answer_parses_citations_from_full_text():
    rag = RAGPipeline(ScriptedLLM(["Within 14 days [1]."]), embedder=HashingEmbedder(128))
    rag.ingest_text("Refunds are issued within 14 days.", doc_id="refunds")
    chunks = rag.retrieve("refund time")
    events = list(rag.stream_answer("refund time", chunks))
    assert "".join(e.data for e in events if e.type == "text") == "Within 14 days [1]."
    answer = events[-1].data
    assert answer.grounded and answer.cited == [1] and answer.sources == chunks
    empty = list(rag.stream_answer("q", []))
    assert empty[-1].data.text.startswith("I don't know")


# --- the HTTP endpoint ---------------------------------------------------------------


def read_sse(response) -> list[tuple[str, dict]]:
    events = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def app_client(llm, **settings) -> TestClient:
    c = TestClient(create_app(llm=llm, embedder=HashingEmbedder(256), settings=Settings(**settings)))
    headers = {"X-API-Key": settings["api_key"]} if "api_key" in settings else {}
    for doc_id, text in (
        ("refunds", "Refunds are issued within 14 days."),
        ("sso", "Admins enable SAML SSO in security settings."),
    ):
        assert c.post("/documents", json={"doc_id": doc_id, "text": text}, headers=headers).status_code == 201
    return c


def test_ask_stream_event_sequence():
    c = app_client(ScriptedLLM(lambda m, s: text_response("Refunds take 14 days [1].")))
    with c.stream("POST", "/ask/stream", json={"question": "How long do refunds take?"}) as response:
        response.read()
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = read_sse(response)
    kinds = [k for k, _ in events]
    assert kinds[0] == "sources" and kinds[-1] == "done" and set(kinds[1:-1]) == {"token"}
    assert events[0][1]["sources"][0]["doc_id"] == "refunds"
    tokens = "".join(d["text"] for k, d in events if k == "token")
    done = events[-1][1]
    assert (
        tokens == done["answer"] == "Refunds take 14 days [1]." and done["grounded"] and done["cited"] == [1]
    )


def test_ask_stream_matches_ask_offline():
    c = app_client(OfflineLLM())
    question = {"question": "How long do refunds take?"}
    plain = c.post("/ask", json=question).json()
    events = read_sse(c.post("/ask/stream", json=question))
    assert events[-1][1]["answer"] == plain["answer"] and events[-1][1]["grounded"] == plain["grounded"]


class RefusingLLM:
    """Streams some text, then the whole fallback chain declines."""

    def chat(self, *a, **k):
        raise AssertionError("not used")

    def stream_chat(self, messages, *, system=None, max_tokens=16000):
        yield StreamEvent("text", "Here is ")
        raise LLMRefusal("policy")


class BrokenLLM(RefusingLLM):
    def stream_chat(self, messages, *, system=None, max_tokens=16000):
        yield StreamEvent("text", "Here is ")
        raise RuntimeError("upstream exploded with secret detail")


def test_ask_stream_reports_refusal_in_band_and_asks_to_discard():
    events = read_sse(app_client(RefusingLLM()).post("/ask/stream", json={"question": "refunds?"}))
    assert [k for k, _ in events] == ["sources", "token", "error"]
    assert events[-1][1] == {
        "code": "refusal",
        "detail": "the model declined: policy",
        "discard_partial": True,
    }


def test_ask_stream_hides_internal_error_details():
    events = read_sse(app_client(BrokenLLM()).post("/ask/stream", json={"question": "refunds?"}))
    assert events[-1][0] == "error" and events[-1][1]["code"] == "internal"
    assert "secret" not in json.dumps(events)


def test_ask_stream_passes_fallback_through_and_requires_auth():
    class FallbackLLM(RefusingLLM):
        def stream_chat(self, messages, *, system=None, max_tokens=16000):
            yield StreamEvent("text", "Within ")
            yield StreamEvent("fallback", "claude-opus-4-8")
            yield StreamEvent("text", "14 days [1].")
            yield StreamEvent("done", text_response("Within 14 days [1]."))

    c = app_client(FallbackLLM(), api_key="k")
    assert c.post("/ask/stream", json={"question": "refunds?"}).status_code == 401
    events = read_sse(c.post("/ask/stream", json={"question": "refunds?"}, headers={"X-API-Key": "k"}))
    assert ("fallback", {"model": "claude-opus-4-8"}) in events
    assert events[-1][1]["answer"] == "Within 14 days [1]."


def test_stream_in_thread_closes_the_source_when_the_consumer_stops():
    """Regression test: a client disconnect must close the upstream generator, not leave it
    suspended (which would keep a real model stream open and generating)."""
    import asyncio
    import threading

    from ailab.api.app import stream_in_thread

    closed = threading.Event()
    produced = []

    def source():
        try:
            for i in range(1000):
                produced.append(i)
                yield f"item{i}"
        finally:
            closed.set()

    async def consume_two():
        agen = stream_in_thread(source)
        got = [await agen.__anext__(), await agen.__anext__()]
        await agen.aclose()  # what Starlette's cancellation amounts to
        return got

    assert asyncio.run(consume_two()) == ["item0", "item1"]
    assert closed.wait(timeout=5), "source generator was never closed"
    assert len(produced) < 1000

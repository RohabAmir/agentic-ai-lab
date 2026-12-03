import json
from pathlib import Path

from fastapi.testclient import TestClient

from ailab.api import Settings, create_app
from ailab.api.offline import OfflineLLM
from ailab.llm import ScriptedLLM, text_response
from ailab.rag import (
    HashingEmbedder,
    HeuristicCondenser,
    LLMCondenser,
    RAGPipeline,
    Turn,
    looks_like_follow_up,
)
from ailab.rag.conversation import StandaloneQuestion, history_messages

FOLLOWUPS = Path(__file__).parent.parent / "examples" / "data" / "eval_v2" / "followups.jsonl"


def test_follow_up_detection():
    assert looks_like_follow_up("Does it work offline?")  # pronoun
    assert looks_like_follow_up("What about GitHub?")  # leading connective
    assert looks_like_follow_up("Are attachments included?")  # very few content words
    assert not looks_like_follow_up("How do I configure SAML single sign-on with Azure AD for my team?")


def test_heuristic_condenser_prepends_previous_question_only_for_follow_ups():
    c = HeuristicCondenser()
    history = [Turn("Do you have a mobile app?", "Yes [1].")]
    assert c.condense(history, "Does it work offline?") == "Do you have a mobile app? Does it work offline?"
    long_q = "How do I configure SAML single sign-on with Azure AD for my team?"
    assert c.condense(history, long_q) == long_q
    assert c.condense([], "Does it work offline?") == "Does it work offline?"


def test_llm_condenser_uses_model_rewrite_and_recent_turns_only():
    llm = ScriptedLLM(parsed=[StandaloneQuestion(query="Does the mobile app work offline?")])
    history = [Turn(f"q{i}", f"a{i}") for i in range(6)] + [Turn("Do you have a mobile app?", "Yes.")]
    assert LLMCondenser(llm, max_turns=2).condense(history, "Does it work offline?") == (
        "Does the mobile app work offline?"
    )
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "User: Do you have a mobile app?" in prompt and "q4" not in prompt and "q5" in prompt
    assert llm.calls[0]["schema"] is StandaloneQuestion


def test_llm_condenser_skips_the_model_without_history_and_falls_back_on_errors():
    llm = ScriptedLLM(parsed=[])  # any parse call raises
    c = LLMCondenser(llm)
    assert c.condense([], "Does it work offline?") == "Does it work offline?"
    assert llm.calls == []
    history = [Turn("Do you have a mobile app?", "Yes.")]
    assert c.condense(history, "Does it work offline?") == "Do you have a mobile app? Does it work offline?"


def test_history_messages_strip_old_citations_clip_and_cap():
    history = [Turn(f"q{i}", f"answer {i} [1][2].") for i in range(10)] + [Turn("long", "x" * 5000)]
    msgs = history_messages(history, max_turns=3, max_answer_chars=100)
    assert [m["role"] for m in msgs] == ["user", "assistant"] * 3
    assert msgs[0]["content"] == "q8" and msgs[1]["content"] == "answer 8."
    assert len(msgs[-1]["content"]) == 100 and msgs[-1]["content"].endswith("…")
    assert history_messages([Turn("q", "[1]")])[1]["content"] == "(no answer)"


def test_pipeline_uses_rewrite_for_retrieval_and_history_for_answering():
    llm = ScriptedLLM(["Yes, it works offline [1]."])
    rag = RAGPipeline(llm, embedder=HashingEmbedder(256))
    rag.ingest_text("Mobile apps support offline mode and sync later.", doc_id="mobile")
    rag.ingest_text("Desktop apps need an internet connection.", doc_id="desktop")
    history = [Turn("Do you have a mobile app?", "Yes, for iOS and Android [1].")]
    assert rag.search_query("Does it work offline?", history).startswith("Do you have a mobile app?")
    answer = rag.query("Does it work offline?", history=history)
    assert answer.grounded
    sent = llm.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert sent[1]["content"] == "Yes, for iOS and Android." and sent[2]["content"].endswith(
        "Does it work offline?"
    )
    assert "only ones you may cite" in llm.calls[0]["system"]


def test_bundled_follow_up_eval_set_is_consistent():
    rows = [json.loads(line) for line in FOLLOWUPS.read_text().splitlines() if line.strip()]
    corpus = {p.stem for p in (FOLLOWUPS.parent / "corpus").glob("*.md")}
    assert len(rows) == 30 and {r["tag"] for r in rows} == {"follow-up", "topic-switch"}
    for r in rows:
        assert set(r["relevant"]) <= corpus and r["first"] and r["followup"] and r["standalone"]
        if r["tag"] == "topic-switch":
            assert r["standalone"] == r["followup"]


# --- API ---------------------------------------------------------------------------------


def api(llm, **settings) -> TestClient:
    c = TestClient(create_app(llm=llm, embedder=HashingEmbedder(256), settings=Settings(**settings)))
    c.post("/documents", json={"doc_id": "mobile", "text": "The mobile apps support offline mode."})
    c.post(
        "/documents", json={"doc_id": "billing", "text": "Invoices are emailed on the first of the month."}
    )
    return c


def test_api_ask_reports_search_query_and_accepts_history():
    c = api(OfflineLLM())
    history = [{"question": "Do you have a mobile app?", "answer": "Yes [1]."}]
    body = c.post("/ask", json={"question": "Does it work offline?", "history": history}).json()
    assert body["search_query"] == "Do you have a mobile app? Does it work offline?"
    assert body["sources"][0]["doc_id"] == "mobile"
    alone = c.post("/ask", json={"question": "When are invoices emailed?"}).json()
    assert alone["search_query"] == "When are invoices emailed?"


def test_api_uses_the_model_condenser_when_a_model_is_configured():
    llm = ScriptedLLM(
        lambda messages, system: text_response("Yes [1]."),
        parsed=[StandaloneQuestion(query="Does the mobile app work offline?")],
    )
    c = api(llm)
    events = c.post(
        "/ask/stream",
        json={"question": "Does it?", "history": [{"question": "Mobile app?", "answer": "Yes."}]},
    ).text
    sources = json.loads(events.split("\n\n")[0].split("data: ", 1)[1])
    assert sources["search_query"] == "Does the mobile app work offline?"


def test_api_validates_history():
    c = api(OfflineLLM())
    too_long = [{"question": "q", "answer": "a"}] * 21
    assert c.post("/ask", json={"question": "x", "history": too_long}).status_code == 422
    assert c.post("/ask", json={"question": "x", "history": [{"answer": "no question"}]}).status_code == 422

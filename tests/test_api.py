import pytest
from fastapi.testclient import TestClient

from ailab.api import Settings, create_app
from ailab.api.offline import OfflineLLM
from ailab.automations import TriageDecision
from ailab.llm import LLMRefusal, ScriptedLLM, text_response
from ailab.rag import BM25, Chunk, HashingEmbedder, HybridRetriever

DOCS = {
    "refunds": "Refunds are issued within 14 days. Request one from Settings > Billing.",
    "sso": "Enterprise admins enable SAML single sign-on in Settings > Security.",
}


def client(llm=None, **settings) -> TestClient:
    app = create_app(llm=llm or OfflineLLM(), embedder=HashingEmbedder(256), settings=Settings(**settings))
    c = TestClient(app)
    for doc_id, text in DOCS.items():
        assert c.post("/documents", json={"doc_id": doc_id, "text": text}).status_code == 201
    return c


def test_health_reports_index_and_model():
    body = client().get("/health").json()
    assert body["status"] == "ok" and body["documents"] == 2 and body["llm"] == "offline-extractive"


def test_api_key_protects_everything_but_health():
    c = TestClient(
        create_app(llm=OfflineLLM(), embedder=HashingEmbedder(64), settings=Settings(api_key="s3cret"))
    )
    assert c.get("/health").status_code == 200
    assert c.get("/documents").status_code == 401
    assert c.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/documents", headers={"X-API-Key": "s3cret"}).json() == {"documents": []}


def test_document_lifecycle_and_replacement():
    c = client()
    assert c.get("/documents").json() == {"documents": ["refunds", "sso"]}
    again = c.post("/documents", json={"doc_id": "refunds", "text": "Refunds now take 30 days."})
    assert again.status_code == 201 and again.json()["replaced"] is True
    hits = c.post("/search", json={"query": "refunds", "k": 5}).json()
    assert [h["text"] for h in hits if h["doc_id"] == "refunds"] == ["Refunds now take 30 days."]
    assert c.delete("/documents/sso").status_code == 204
    assert c.delete("/documents/sso").status_code == 404
    assert c.get("/documents").json() == {"documents": ["refunds"]}


def test_input_validation():
    c = client()
    assert c.post("/documents", json={"doc_id": "../etc/passwd", "text": "x"}).status_code == 422
    assert c.post("/documents", json={"doc_id": "ok", "text": ""}).status_code == 422
    assert c.post("/search", json={"query": "x", "k": 0}).status_code == 422
    assert c.post("/search", json={"query": "x", "mode": "magic"}).status_code == 422


def test_search_modes_return_scored_hits():
    c = client()
    for mode in ("hybrid", "dense", "sparse"):
        hits = c.post("/search", json={"query": "SAML single sign-on", "k": 1, "mode": mode}).json()
        assert hits[0]["doc_id"] == "sso" and hits[0]["chunk_id"] == "sso#0"
    # The per-request mode must not leak into later requests.
    assert c.app.state.rag.retriever.mode == "hybrid"


def test_ask_returns_grounded_answer_with_sources():
    llm = ScriptedLLM(lambda messages, system: text_response("Within 14 days [1]."))
    body = client(llm).post("/ask", json={"question": "How long do refunds take?"}).json()
    assert body["answer"] == "Within 14 days [1]." and body["grounded"] is True and body["cited"] == [1]
    assert body["sources"][0]["doc_id"] == "refunds" and body["sources"][0]["n"] == 1


def test_offline_ask_quotes_the_top_source():
    body = client().post("/ask", json={"question": "How long do refunds take?"}).json()
    assert body["answer"] == "Refunds are issued within 14 days. [1]" and body["grounded"]


def test_model_refusal_becomes_422():
    def refuse(messages, system):
        raise LLMRefusal("policy")

    response = client(ScriptedLLM(refuse)).post("/ask", json={"question": "anything"})
    assert response.status_code == 422 and "declined" in response.json()["detail"]


def decision(**kw) -> TriageDecision:
    return TriageDecision(
        **{"category": "how_to", "priority": "low", "confidence": 0.9, "summary": "s", **kw}
    )


def test_triage_finishes_or_waits_for_review():
    llm = ScriptedLLM(
        lambda m, s: text_response("Request one from Settings > Billing [1]."),
        parsed=[
            decision(category="billing"),
            decision(category="account", priority="urgent", summary="Locked out"),
        ],
    )
    c = client(llm)
    done = c.post("/triage", json={"subject": "Refund?", "body": "Charged twice"}).json()
    assert done["status"] == "done" and done["action"] == "reply" and done["path"] == ["classify", "draft"]
    assert c.post(f"/triage/{done['run_id']}/review", json={"approved": True}).status_code == 409

    waiting = c.post("/triage", json={"subject": "Locked out", "body": "URGENT"}).json()
    assert waiting["status"] == "needs_review" and waiting["action"] is None
    assert c.get(f"/triage/{waiting['run_id']}").json()["status"] == "needs_review"
    reviewed = c.post(f"/triage/{waiting['run_id']}/review", json={"approved": False}).json()
    assert reviewed["status"] == "done" and reviewed["action"] == "issue"
    assert reviewed["issue_title"] == "[urgent] Locked out"
    assert c.get("/triage/nope").status_code == 404


def test_triage_run_store_is_bounded():
    llm = ScriptedLLM(lambda m, s: text_response("x [1]"), parsed=lambda m: decision(category="bug"))
    c = client(llm, max_triage_runs=2)
    ids = [c.post("/triage", json={"subject": f"t{i}"}).json()["run_id"] for i in range(3)]
    assert c.get(f"/triage/{ids[0]}").status_code == 404
    assert c.get(f"/triage/{ids[2]}").status_code == 200


def test_offline_llm_rules():
    llm = OfflineLLM()
    d = llm.parse(
        [{"role": "user", "content": "Subject: App crashes\n\nExport fails with error 500"}], TriageDecision
    )
    assert d.category == "bug" and d.priority == "high" and d.summary == "App crashes"
    assert llm.parse([{"role": "user", "content": "Subject: hello"}], TriageDecision).category == "other"
    assert "don't know" in llm.chat([{"role": "user", "content": "no sources here"}]).text
    with pytest.raises(NotImplementedError):
        llm.parse([{"role": "user", "content": "x"}], Settings)


def test_bm25_remove_and_retriever_delete_doc():
    bm25 = BM25()
    bm25.add(["a", "b"], ["refund policy", "refund window"])
    assert bm25.remove(["a", "missing"]) == 1
    assert bm25.df["refund"] == 1 and "policy" not in bm25.df
    assert [i for i, _ in bm25.search("refund policy")] == ["b"]

    r = HybridRetriever(HashingEmbedder(64))
    r.add(
        [
            Chunk("x#0", "alpha", {"doc_id": "x"}),
            Chunk("x#1", "beta", {"doc_id": "x"}),
            Chunk("y#0", "gamma", {"doc_id": "y"}),
        ]
    )
    assert r.delete_doc("x") == 2 and r.doc_ids() == ["y"] and len(r.store) == 1
    assert r.delete_doc("x") == 0


def test_web_ui_is_served():
    c = client()
    page = c.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert '<script src="/static/app.js"' in page.text
    assert c.get("/static/app.js").status_code == 200
    assert c.get("/static/app.css").status_code == 200
    assert "/" not in c.get("/openapi.json").json()["paths"]


def test_web_ui_page_loads_without_api_key_but_api_calls_need_it():
    c = TestClient(create_app(llm=OfflineLLM(), embedder=HashingEmbedder(64), settings=Settings(api_key="k")))
    assert c.get("/").status_code == 200
    assert c.get("/static/app.js").status_code == 200
    assert c.get("/documents").status_code == 401


def test_auto_embedder_falls_back_to_hashing_without_the_neural_extra(monkeypatch):
    import importlib.util

    from ailab.api import app as app_module

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "sentence_transformers" else real(name, *a),
    )
    emb = app_module.make_embedder("auto")
    assert isinstance(emb, HashingEmbedder) and app_module.embedder_name(emb) == f"hashing-{emb.dim}"
    assert isinstance(app_module.make_embedder("hashing"), HashingEmbedder)


def test_health_reports_the_embedder():
    assert client().get("/health").json()["embedder"] == "hashing-256"

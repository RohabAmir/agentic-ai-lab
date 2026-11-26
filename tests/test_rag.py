from ailab.llm import ScriptedLLM
from ailab.rag import BM25, HashingEmbedder, RAGPipeline, chunk_text, reciprocal_rank_fusion

DOCS = {
    "refunds": "Refunds are issued within 14 days of purchase. Contact billing to request one.",
    "sso": "Single sign-on supports SAML and OIDC. Admins enable SSO in the security settings.",
    "limits": "The free plan allows 100 API requests per minute. Pro allows 1000 per minute.",
}


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, size=200, overlap=40, doc_id="d")
    assert len(chunks) > 5
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[1].id == "d#1" and chunks[1].metadata["chunk"] == 1
    # Overlap: the start of each chunk repeats the end of the previous one.
    assert chunks[1].text.split()[0] in chunks[0].text


def test_embedder_is_deterministic_and_normalized():
    e = HashingEmbedder(dim=256)
    a, b = e.embed(["refund policy", "refund policy"])
    assert (a == b).all() and abs((a**2).sum() - 1) < 1e-5


def test_bm25_and_rrf():
    bm25 = BM25()
    bm25.add(list(DOCS), list(DOCS.values()))
    assert bm25.search("SAML login", k=1)[0][0] == "sso"
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert fused[0][0] == "b"


def _pipeline(answer: str) -> RAGPipeline:
    rag = RAGPipeline(ScriptedLLM([answer]), top_k=2)
    for doc_id, text in DOCS.items():
        rag.ingest_text(text, doc_id=doc_id)
    return rag


def test_pipeline_retrieves_and_cites():
    rag = _pipeline("Refunds take up to 14 days [1].")
    answer = rag.query("How long do refunds take?")
    assert answer.sources[0].metadata["doc_id"] == "refunds"
    assert answer.cited == [1] and answer.grounded
    prompt = rag.llm.calls[0]["messages"][0]["content"]
    assert "[1] (from refunds)" in prompt


def test_answer_without_citations_is_not_grounded():
    assert not _pipeline("Probably 30 days.").query("refund time?").grounded
    assert not _pipeline("See [9].").query("refund time?").grounded

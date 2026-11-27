import numpy as np

from ailab.llm import ScriptedLLM
from ailab.rag import (
    Chunk,
    CrossEncoderReranker,
    HashingEmbedder,
    HybridRetriever,
    LLMReranker,
    RAGPipeline,
    RerankingRetriever,
)
from ailab.rag.rerank import Grades, PassageGrade

CHUNKS = [Chunk(f"d{i}#0", text, {"doc_id": f"d{i}"}) for i, text in enumerate(["alpha", "beta", "gamma"])]


class FakeCrossEncoder:
    """Scores a pair by a fixed table keyed on passage text; records the pairs it saw."""

    def __init__(self, table):
        self.table = table
        self.pairs = []

    def predict(self, pairs, batch_size=32):
        self.pairs += pairs
        return np.array([self.table.get(text, 0.0) for _, text in pairs])


def test_cross_encoder_reorders_by_score_and_truncates():
    model = FakeCrossEncoder({"alpha": 0.1, "beta": 0.9, "gamma": 0.5})
    ranked = CrossEncoderReranker(model=model).rerank("q", CHUNKS, top_k=2)
    assert [c.id for c in ranked] == ["d1#0", "d2#0"]
    assert model.pairs == [("q", "alpha"), ("q", "beta"), ("q", "gamma")]


def test_cross_encoder_ties_keep_first_stage_order_and_empty_input():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder({}))
    assert [c.id for c in reranker.rerank("q", CHUNKS, 3)] == ["d0#0", "d1#0", "d2#0"]
    assert reranker.rerank("q", [], 3) == []


def test_llm_reranker_uses_grades_and_sinks_ungraded_passages():
    grades = Grades(
        grades=[
            PassageGrade(index=2, score=3),
            PassageGrade(index=0, score=1),
            PassageGrade(index=99, score=3),  # out of range: ignored
        ]
    )
    llm = ScriptedLLM(parsed=[grades])
    ranked = LLMReranker(llm).rerank("which is gamma?", CHUNKS, top_k=3)
    assert [c.id for c in ranked] == ["d2#0", "d0#0", "d1#0"]
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "Query: which is gamma?" in prompt and "[2] gamma" in prompt
    assert llm.calls[0]["schema"] is Grades


def test_reranking_retriever_reranks_a_larger_candidate_set():
    base = HybridRetriever(HashingEmbedder(128), mode="sparse")
    base.add([Chunk(f"c{i}", f"refund policy part {i}", {"doc_id": f"c{i}"}) for i in range(6)])
    model = FakeCrossEncoder({"refund policy part 5": 9.0})
    retriever = RerankingRetriever(base, CrossEncoderReranker(model=model), candidates=6)
    top = retriever.retrieve("refund policy", k=2)
    assert top[0].id == "c5" and len(top) == 2
    assert len(model.pairs) == 6  # reranker saw all candidates, not just k


def test_pipeline_uses_reranker_when_given():
    model = FakeCrossEncoder({"SSO is configured in security settings.": 5.0})
    rag = RAGPipeline(
        ScriptedLLM(["Use security settings [1]."]),
        reranker=CrossEncoderReranker(model=model),
        top_k=1,
    )
    rag.ingest_text("Refunds take 14 days.", doc_id="refunds")
    rag.ingest_text("SSO is configured in security settings.", doc_id="sso")
    answer = rag.query("refunds")  # lexically closer to "refunds", but the reranker prefers sso
    assert answer.sources[0].metadata["doc_id"] == "sso"

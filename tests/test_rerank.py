import numpy as np
import pytest

from ailab.llm import ScriptedLLM
from ailab.rag import (
    Chunk,
    CrossEncoderReranker,
    HashingEmbedder,
    HybridRetriever,
    LLMReranker,
    RAGPipeline,
    RerankingRetriever,
    blend_scores,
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


# --- score blending ---------------------------------------------------------------


def test_blend_scores_minmax_and_rank():
    first, second = [10.0, 5.0, 0.0], [0.0, 1.0, 4.0]
    assert blend_scores(first, second, 0.0) == [1.0, 0.5, 0.0]
    assert blend_scores(first, second, 1.0) == [0.0, 0.25, 1.0]
    assert blend_scores(first, second, 0.5) == pytest.approx([0.5, 0.375, 0.5])
    ranked = blend_scores(first, second, 0.5, method="rank")
    assert ranked[1] > 0 and ranked[0] == pytest.approx(ranked[2])  # mirror-image ranks tie
    assert blend_scores([1.0, 1.0], [2.0, 2.0], 0.5) == [1.0, 1.0]  # constant lists don't divide by zero
    assert blend_scores([], [], 0.5) == []


@pytest.mark.parametrize(
    "args", [([1.0], [1.0, 2.0], 0.5, "minmax"), ([1.0], [1.0], 1.5, "minmax"), ([1.0], [1.0], 0.5, "zscore")]
)
def test_blend_scores_rejects_bad_arguments(args):
    with pytest.raises(ValueError):
        blend_scores(*args)


def _scored_base():
    base = HybridRetriever(HashingEmbedder(128), mode="dense")
    base.add(
        [
            Chunk(f"c{i}", text, {"doc_id": f"c{i}"})
            for i, text in enumerate(["refund policy", "refund", "sso"])
        ]
    )
    return base


def test_retrieve_scored_matches_retrieve_and_is_sorted():
    base = _scored_base()
    scored = base.retrieve_scored("refund policy", k=3)
    assert [c.id for c, _ in scored] == [c.id for c in base.retrieve("refund policy", k=3)]
    assert [s for _, s in scored] == sorted((s for _, s in scored), reverse=True)


def test_alpha_moves_between_first_stage_and_reranker():
    base = _scored_base()
    first_order = [c.id for c in base.retrieve("refund policy", k=3)]
    model = FakeCrossEncoder({"sso": 10.0, "refund": 0.0, "refund policy": 0.0})
    pick = lambda alpha: [  # noqa: E731
        c.id
        for c in RerankingRetriever(base, CrossEncoderReranker(model=model), 3, alpha=alpha).retrieve(
            "refund policy", k=3
        )
    ]
    assert pick(0.0) == first_order  # first stage only; reranker not even called
    assert model.pairs == []
    assert pick(1.0)[0] == "c2"  # reranker only
    assert pick(0.2)[0] == first_order[0]  # mostly first stage


def test_blending_falls_back_to_rank_order_without_scores():
    class PlainRetriever:
        def retrieve(self, query, k=4, candidates=20, where=None):
            return CHUNKS[:k]

    model = FakeCrossEncoder({"gamma": 1.0})
    top = RerankingRetriever(PlainRetriever(), CrossEncoderReranker(model=model), 3, alpha=0.5).retrieve(
        "q", k=3
    )
    assert top[0].id == "d0#0"  # first by rank (1.0 + 0) beats gamma (0 + 1.0) on the tie-break
    with pytest.raises(ValueError):
        RerankingRetriever(PlainRetriever(), CrossEncoderReranker(model=model), alpha=2)


def test_llm_reranker_scores_give_ungraded_passages_minus_one():
    llm = ScriptedLLM(parsed=[Grades(grades=[PassageGrade(index=1, score=2)])])
    assert LLMReranker(llm).scores("q", CHUNKS) == [-1.0, 2.0, -1.0]

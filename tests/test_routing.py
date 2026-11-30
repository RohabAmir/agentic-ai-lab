import pytest

from ailab.llm import ScriptedLLM
from ailab.rag import (
    BM25,
    Chunk,
    HashingEmbedder,
    HybridRetriever,
    LLMRouter,
    RoutedRetriever,
    ThresholdRouter,
    dense_confidence,
    lexical_strength,
)
from ailab.rag.routing import RouteChoice


def test_lexical_strength_is_high_for_corpus_words_and_zero_without_matches():
    bm25 = BM25()
    bm25.add(["a", "b"], ["refund policy for annual plans", "single sign-on with okta"])
    feature = lexical_strength(bm25)
    assert feature("refund policy") > feature("refund policy money back cash") > 0
    assert feature("totally unrelated words") == 0.0
    assert feature("the and of") == 0.0  # only stopwords: no terms to match


def test_dense_confidence_returns_top_similarity():
    r = HybridRetriever(HashingEmbedder(256), mode="dense")
    assert dense_confidence(r)("anything") == 0.0  # empty index
    r.add([Chunk("a#0", "refund policy", {"doc_id": "a"})])
    assert dense_confidence(r)("refund policy") == pytest.approx(1.0, abs=1e-5)


def test_threshold_router_compares_feature_to_threshold():
    router = ThresholdRouter(lambda q: len(q), threshold=5, above="rerank", below="dense")
    assert router.route("short") == "rerank"  # equal counts as above
    assert router.route("tiny") == "dense"


class FixedRetriever:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def retrieve(self, query, k=4, candidates=20, where=None):
        self.calls.append((query, k, candidates, where))
        return [Chunk(f"{self.name}#0", self.name, {"doc_id": self.name})]


def test_routed_retriever_dispatches_and_counts_decisions():
    dense, rerank = FixedRetriever("dense"), FixedRetriever("rerank")
    routed = RoutedRetriever({"dense": dense, "rerank": rerank}, ThresholdRouter(len, 10, "rerank", "dense"))
    assert routed.retrieve("short q", k=2)[0].id == "dense#0"
    assert routed.retrieve("a much longer query", k=2, where={"lang": "en"})[0].id == "rerank#0"
    assert rerank.calls == [("a much longer query", 2, 20, {"lang": "en"})]
    assert routed.decisions == {"dense": 1, "rerank": 1}


def test_routed_retriever_rejects_unknown_routes():
    with pytest.raises(ValueError):
        RoutedRetriever({}, ThresholdRouter(len, 1, "a", "b"))
    routed = RoutedRetriever({"dense": FixedRetriever("dense")}, ThresholdRouter(len, 1, "nope", "dense"))
    with pytest.raises(KeyError):
        routed.retrieve("query")


def test_llm_router_picks_described_route_and_falls_back_on_unknown_answers():
    llm = ScriptedLLM(
        parsed=[
            RouteChoice(route="rerank", reason="Mentions a specific product term."),
            RouteChoice(route="something-else", reason="Confused."),
        ]
    )
    router = LLMRouter(
        llm,
        {"dense": "Conversational or paraphrased questions.", "rerank": "Precise product terms."},
        "dense",
    )
    assert router.route("Okta SCIM token") == "rerank"
    assert router.route("why is it broken") == "dense"
    assert "- rerank: Precise product terms." in llm.calls[0]["system"]
    assert llm.calls[0]["schema"] is RouteChoice
    with pytest.raises(ValueError):
        LLMRouter(llm, {"dense": "x"}, default="rerank")

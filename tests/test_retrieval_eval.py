from pathlib import Path

import numpy as np
import pytest

from ailab.rag import (
    BM25,
    Chunk,
    EvalExample,
    HashingEmbedder,
    HybridRetriever,
    SentenceTransformerEmbedder,
    evaluate_retrieval,
    load_eval_set,
    reciprocal_rank_fusion,
)
from ailab.rag.evaluation import hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank, unique_docs

EVAL_DIR = Path(__file__).parent.parent / "examples" / "data" / "eval"


def test_metrics_on_hand_computed_examples():
    ranked = ["b", "a", "c", "d"]
    assert hit_at_k(ranked, {"a"}, 1) == 0 and hit_at_k(ranked, {"a"}, 2) == 1
    assert recall_at_k(ranked, {"a", "d"}, 2) == 0.5
    assert reciprocal_rank(ranked, {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {"z"}) == 0
    # One relevant doc at rank 2: DCG = 1/log2(3), ideal = 1.
    assert ndcg_at_k(ranked, {"a"}, 3) == pytest.approx(1 / np.log2(3))
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)


def test_unique_docs_keeps_best_rank_per_document():
    chunks = [Chunk(f"{d}#{i}", "", {"doc_id": d}) for d, i in [("x", 0), ("y", 0), ("x", 1)]]
    assert unique_docs(chunks) == ["x", "y"]


def test_evaluate_retrieval_and_failures():
    docs = {"q1": ["a", "b"], "q2": ["c", "a"], "q3": ["c"]}

    def retrieve(query):
        return [Chunk(f"{d}#0", "", {"doc_id": d}) for d in docs[query]]

    examples = [
        EvalExample("q1", frozenset({"a"}), "keyword"),
        EvalExample("q2", frozenset({"a"}), "paraphrase"),
        EvalExample("q3", frozenset({"a"}), "paraphrase"),
    ]
    report = evaluate_retrieval(retrieve, examples, k=2)
    assert report.summary()["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert report.summary("keyword")["hit"] == 1.0
    assert report.summary("paraphrase")["hit"] == 0.5
    assert [f["query"] for f in report.failures()] == ["q3"]
    assert report.tags == ["keyword", "paraphrase"]


def test_bundled_eval_set_is_consistent():
    examples = load_eval_set(EVAL_DIR / "queries.jsonl")
    corpus = {p.stem for p in (EVAL_DIR / "corpus").glob("*.md")}
    assert len(examples) == 40
    assert {ex.tag for ex in examples} == {"keyword", "paraphrase"}
    assert all(ex.relevant <= corpus for ex in examples)


def test_bm25_ignores_stopwords():
    bm25 = BM25()
    bm25.add(["filler", "offline"], ["can i do it with my account", "offline mode syncs changes"])
    assert [i for i, _ in bm25.search("can I work offline with my phone")] == ["offline"]


def test_weighted_rrf_prefers_the_heavier_list():
    assert reciprocal_rank_fusion([["a", "b"], ["b", "a"]], weights=[3, 1])[0][0] == "a"
    assert reciprocal_rank_fusion([["a", "b"], ["b", "a"]], weights=[1, 3])[0][0] == "b"


def test_retriever_modes():
    chunks = [
        Chunk("refunds#0", "refunds are issued within 14 days", {"doc_id": "refunds"}),
        Chunk("sso#0", "saml single sign-on for enterprise", {"doc_id": "sso"}),
    ]
    for mode in HybridRetriever.MODES:
        r = HybridRetriever(HashingEmbedder(256), mode=mode)
        r.add(chunks)
        assert r.retrieve("saml sign-on", k=1)[0].id == "sso#0"
    with pytest.raises(ValueError):
        HybridRetriever(HashingEmbedder(), mode="magic")


class FakeSentenceModel:
    """Stands in for a sentence-transformers model: records inputs, returns fixed vectors."""

    def __init__(self):
        self.seen: list[str] = []

    def get_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        assert kwargs["normalize_embeddings"] is True
        self.seen += texts
        return np.array([[1.0, 0.0] if "refund" in t else [0.0, 1.0] for t in texts])


def test_sentence_transformer_embedder_applies_query_prefix_only_to_queries():
    model = FakeSentenceModel()
    emb = SentenceTransformerEmbedder("fake", query_prefix="query: ", model=model)
    assert emb.dim == 2
    assert emb.embed(["a refund doc"]).dtype == np.float32
    emb.embed_query("refund?")
    assert model.seen == ["a refund doc", "query: refund?"]

    r = HybridRetriever(emb, mode="dense")
    r.add([Chunk("r#0", "refund policy", {"doc_id": "r"}), Chunk("s#0", "sso", {"doc_id": "s"})])
    assert r.retrieve("refund please", k=1)[0].id == "r#0"

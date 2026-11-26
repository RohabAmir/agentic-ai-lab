import numpy as np
import pytest

from ailab.vectordb import HNSWIndex, VectorStore


def clustered(n_clusters=20, per=100, dim=48, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim))
    data = np.vstack([c + noise * rng.normal(size=(per, dim)) for c in centers])
    return [str(i) for i in range(len(data))], data.astype(np.float32), rng


def recall_at_k(index, exact, queries, k=10, ef=None):
    hits = 0
    for q in queries:
        truth = {r.id for r in exact.search(q, k=k)}
        hits += len(truth & {i for i, _ in index.search(q, k=k, ef=ef)})
    return hits / (k * len(queries))


@pytest.fixture(scope="module")
def built():
    ids, data, rng = clustered()
    index = HNSWIndex(dim=data.shape[1], M=12, ef_construction=100, seed=1).add(ids, data)
    exact = VectorStore(data.shape[1])
    exact.upsert(ids, data)
    queries = data[rng.choice(len(data), 50, replace=False)] + 0.05 * rng.normal(size=(50, data.shape[1]))
    return index, exact, queries


def test_high_recall_against_exact_search(built):
    index, exact, queries = built
    assert recall_at_k(index, exact, queries, ef=64) >= 0.95


def test_larger_ef_does_not_reduce_recall(built):
    index, exact, queries = built
    assert recall_at_k(index, exact, queries, ef=200) >= recall_at_k(index, exact, queries, ef=10)


def test_search_scans_a_fraction_of_the_corpus(built):
    index, _, queries = built
    index.distance_evals = 0
    for q in queries:
        index.search(q, k=10, ef=64)
    assert index.distance_evals / len(queries) < 0.5 * len(index)


def test_graph_invariants(built):
    index, _, _ = built
    stats = index.stats()
    assert stats["nodes"] == 2000 and stats["layers"] >= 2
    assert stats["max_degree_l0"] <= index.M0
    for layer, graph in enumerate(index._graph):
        cap = index.M0 if layer == 0 else index.M
        for node, links in graph.items():
            assert len(links) <= cap and node not in links
            assert all(layer <= index._levels[n] for n in links)


def test_exact_match_is_found_first(built):
    index, exact, _ = built
    vec, _ = exact.get("123")
    top_id, score = index.search(vec, k=1)[0]
    assert top_id == "123" and score == pytest.approx(1.0, abs=1e-5)


def test_edge_cases():
    index = HNSWIndex(dim=3)
    assert index.search(np.ones(3)) == []
    index.add(["a"], np.array([1.0, 0, 0]))
    assert index.search(np.ones(3), k=5) == [("a", pytest.approx(1 / np.sqrt(3), abs=1e-5))]
    index.add(["b", "c"], np.array([[0, 1.0, 0], [0, 0, 1.0]]))
    assert [i for i, _ in index.search(np.array([0, 0.1, 1.0]), k=2)] == ["c", "b"]
    with pytest.raises(ValueError):
        index.add(["a"], np.ones((1, 3)))
    with pytest.raises(ValueError):
        index.add(["d"], np.ones((1, 4)))


def test_same_seed_builds_same_graph():
    ids, data, _ = clustered(n_clusters=5, per=40, dim=16)
    a = HNSWIndex(16, M=8, seed=7).add(ids, data)
    b = HNSWIndex(16, M=8, seed=7).add(ids, data)
    assert a._graph == b._graph and a._entry == b._entry

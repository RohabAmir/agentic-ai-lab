import json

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


# --- deletes, rebuild and persistence -----------------------------------------------


def small_index(**kwargs):
    ids, data, rng = clustered(n_clusters=8, per=50, dim=24, seed=3)
    index = HNSWIndex(24, M=8, ef_construction=64, seed=5, **kwargs).add(ids, data)
    exact = VectorStore(24)
    exact.upsert(ids, data)
    queries = data[rng.choice(len(data), 30, replace=False)] + 0.05 * rng.normal(size=(30, 24))
    return index, exact, queries


def test_deleted_ids_are_never_returned_and_recall_holds():
    index, exact, queries = small_index()
    doomed = [str(i) for i in range(0, 400, 3)]  # a third of the index
    assert index.delete(doomed + ["not-there"]) == len(doomed)
    exact.delete(doomed)
    assert len(index) == 400 - len(doomed) and index.stats()["tombstones"] == len(doomed)
    assert all(d not in index for d in doomed)
    for q in queries:
        assert not {i for i, _ in index.search(q, k=10)} & set(doomed)
    assert recall_at_k(index, exact, queries, ef=64) >= 0.95


def test_search_widens_when_tombstones_crowd_out_results():
    index, _, queries = small_index()
    keep = {"7", "123", "391"}
    index.delete([i for i in list(index._pos) if i not in keep])
    # ef=3 would only see tombstones near most queries; the search must widen to find all 3.
    assert {i for i, _ in index.search(queries[0], k=3, ef=3)} == keep
    index.delete(keep)
    assert index.search(queries[0], k=3) == []


def test_deleting_the_entry_point_keeps_search_working():
    index, exact, queries = small_index()
    entry_id = index._ids[index._entry]
    index.delete([entry_id])
    exact.delete([entry_id])
    assert entry_id not in {i for q in queries for i, _ in index.search(q, k=5)}
    assert recall_at_k(index, exact, queries, ef=64) >= 0.95


def test_deleted_id_can_be_added_again():
    index, exact, _ = small_index()
    vec, _ = exact.get("42")
    index.delete(["42"])
    assert index.search(vec, k=1)[0][0] != "42"
    index.add(["42"], -vec)  # new vector under the same id
    assert index.search(-vec, k=1)[0][0] == "42"
    assert len(index) == 400 and index.stats()["tombstones"] == 1
    with pytest.raises(ValueError):
        index.add(["42"], vec[None, :])  # live ids still can't be added twice


def test_rebuild_drops_tombstones_and_keeps_recall():
    index, exact, queries = small_index()
    doomed = [str(i) for i in range(200)]
    index.delete(doomed)
    exact.delete(doomed)
    index.rebuild()
    assert index.stats()["tombstones"] == 0 and len(index._ids) == len(index) == 200
    assert recall_at_k(index, exact, queries, ef=64) >= 0.95
    assert index.get("300") == pytest.approx(exact.get("300")[0], abs=1e-5)


def test_auto_rebuild_past_tombstone_ratio():
    index, _, _ = small_index(max_tombstone_ratio=0.25)
    index.delete([str(i) for i in range(90)])  # 22.5%: below the limit
    assert index.stats()["tombstones"] == 90
    index.delete([str(i) for i in range(90, 110)])  # 27.5%: triggers a rebuild
    assert index.stats()["tombstones"] == 0 and len(index) == 290
    with pytest.raises(ValueError):
        HNSWIndex(4, max_tombstone_ratio=1.5)


def test_save_load_roundtrip_is_exact(tmp_path):
    index, _, queries = small_index()
    index.delete([str(i) for i in range(0, 400, 5)])
    index.save(tmp_path / "idx")
    loaded = HNSWIndex.load(tmp_path / "idx")
    assert loaded._graph == index._graph and loaded._entry == index._entry
    assert len(loaded) == len(index) and loaded.stats() == index.stats()
    for q in queries:
        assert loaded.search(q, k=10) == index.search(q, k=10)
    assert not (tmp_path / "idx" / "manifest.json.tmp").exists()


def test_loaded_index_keeps_growing_deterministically(tmp_path):
    index, _, _ = small_index()
    index.save(tmp_path / "idx")
    loaded = HNSWIndex.load(tmp_path / "idx")
    new = np.random.default_rng(9).normal(size=(40, 24)).astype(np.float32)
    new_ids = [f"new{i}" for i in range(40)]
    index.add(new_ids, new)
    loaded.add(new_ids, new)  # same random levels because the RNG state was saved
    assert loaded._graph == index._graph and loaded._levels == index._levels


def test_load_rejects_bad_files(tmp_path):
    index, _, _ = small_index()
    index.save(tmp_path / "idx")
    manifest = tmp_path / "idx" / "manifest.json"
    data = json.loads(manifest.read_text())
    data["format_version"] = 99
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="format version"):
        HNSWIndex.load(tmp_path / "idx")
    data["format_version"] = HNSWIndex.FORMAT_VERSION
    data["ids"] = data["ids"][:-1]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="does not match"):
        HNSWIndex.load(tmp_path / "idx")

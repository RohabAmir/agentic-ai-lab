import numpy as np
import pytest

from ailab.vectordb import IVFIndex, VectorStore


def test_cosine_search_returns_nearest_first():
    store = VectorStore(dim=3)
    store.upsert(["x", "y", "z"], np.eye(3), [{"axis": "x"}, {"axis": "y"}, {"axis": "z"}])
    results = store.search(np.array([0.9, 0.1, 0.0]), k=2)
    assert [r.id for r in results] == ["x", "y"]
    assert results[0].score > results[1].score


def test_upsert_overwrites_and_delete_reindexes():
    store = VectorStore(dim=2)
    store.upsert(["a", "b"], np.array([[1, 0], [0, 1]]))
    store.upsert(["a"], np.array([[0, 1]]), [{"v": 2}])
    assert len(store) == 2
    assert store.get("a")[1] == {"v": 2}
    assert store.delete(["a", "missing"]) == 1
    assert "a" not in store and store.search(np.array([0, 1]), k=1)[0].id == "b"


def test_metadata_filters():
    store = VectorStore(dim=2)
    store.upsert(
        ["a", "b", "c"],
        np.ones((3, 2)),
        [{"lang": "en", "year": 2024}, {"lang": "de", "year": 2025}, {"lang": "en", "year": 2026}],
    )
    ids = lambda where: {r.id for r in store.search(np.ones(2), k=10, where=where)}  # noqa: E731
    assert ids({"lang": "en"}) == {"a", "c"}
    assert ids({"year": {"$gte": 2025}}) == {"b", "c"}
    assert ids({"lang": {"$in": ["de"]}, "year": {"$lt": 2026}}) == {"b"}


def test_save_and_load_roundtrip(tmp_path):
    store = VectorStore(dim=4, metric="dot")
    store.upsert(["a"], np.arange(4), [{"k": 1}])
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.metric == "dot" and loaded.get("a")[1] == {"k": 1}


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        VectorStore(dim=3).upsert(["a"], np.ones(4))


def test_ivf_recall_against_exact_search():
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(8, 32))
    data = np.vstack([c + 0.1 * rng.normal(size=(50, 32)) for c in centers])
    ids = [str(i) for i in range(len(data))]
    exact = VectorStore(32)
    exact.upsert(ids, data)
    ivf = IVFIndex(n_lists=8, n_probe=2).build(ids, data)
    hits = total = 0
    for q in data[::25]:
        truth = {r.id for r in exact.search(q, k=10)}
        hits += len(truth & {i for i, _ in ivf.search(q, k=10)})
        total += 10
    assert hits / total > 0.9
    assert ivf.scanned_fraction() <= 0.5  # worst case: the 2 largest of 8 lists

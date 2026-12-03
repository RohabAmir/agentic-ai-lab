import json

import pytest
from fastapi.testclient import TestClient

from ailab.api import Settings, create_app
from ailab.api.offline import OfflineLLM
from ailab.llm import ScriptedLLM
from ailab.rag import HashingEmbedder, RAGPipeline, persistence
from ailab.rag.persistence import DurableStore, PersistenceError, current_snapshot, log_name
from ailab.vectordb import VectorStore

DOCS = {
    "refunds": "Refunds are issued within 14 days. Request one from Settings > Billing.",
    "sso": "Enterprise admins enable SAML single sign-on in Settings > Security.",
    "mobile": "The mobile apps support offline mode and sync when back online.",
}


def pipeline(dim=256, chunk_size=800, overlap=100) -> RAGPipeline:
    return RAGPipeline(ScriptedLLM([]), embedder=HashingEmbedder(dim), chunk_size=chunk_size, overlap=overlap)


def filled() -> RAGPipeline:
    rag = pipeline()
    for doc_id, text in DOCS.items():
        rag.ingest_text(text, doc_id=doc_id, team="support")
    return rag


def scored(rag, query="offline mode on phones"):
    return [(c.id, round(s, 6)) for c, s in rag.retriever.retrieve_scored(query, k=3)]


def test_load_returns_none_when_nothing_saved(tmp_path):
    assert persistence.load(pipeline(), tmp_path / "nothing") is None


def test_round_trip_restores_index_and_documents_exactly(tmp_path):
    rag = filled()
    persistence.save(rag, tmp_path)
    loaded = pipeline()
    assert persistence.load(loaded, tmp_path) == "snapshot"
    assert loaded.documents == rag.documents
    assert loaded.retriever.chunks.keys() == rag.retriever.chunks.keys()
    for query in ("offline mode on phones", "SAML sign-on", "refund days"):
        assert scored(loaded, query) == scored(rag, query)
    assert loaded.retriever.chunks["refunds#0"].metadata == {
        "team": "support",
        "doc_id": "refunds",
        "chunk": 0,
    }


def test_changed_settings_rebuild_from_documents(tmp_path):
    persistence.save(filled(), tmp_path)
    other = pipeline(dim=128, chunk_size=40, overlap=10)  # different embedder size and chunking
    assert persistence.load(other, tmp_path) == "rebuilt"
    assert other.documents.keys() == DOCS.keys()
    assert other.retriever.store.dim == 128
    assert len(other.retriever.chunks) > len(DOCS)  # re-chunked with the new size
    assert scored(other, "SAML single sign-on")[0][0].startswith("sso#")


def test_only_the_latest_snapshot_is_kept(tmp_path):
    rag = filled()
    for _ in range(3):
        persistence.save(rag, tmp_path)
    snaps = [d for d in tmp_path.glob("snap-*") if d.is_dir()]
    assert len(snaps) == 1 and (tmp_path / "CURRENT").read_text() == snaps[0].name


def test_crash_mid_save_leaves_previous_snapshot_live(tmp_path, monkeypatch):
    rag = filled()
    persistence.save(rag, tmp_path)
    rag.delete_doc("sso")

    def crash(self, path):
        raise OSError("disk full")

    monkeypatch.setattr(VectorStore, "save", crash)
    with pytest.raises(OSError):
        persistence.save(rag, tmp_path)
    monkeypatch.undo()

    survivor = pipeline()
    assert persistence.load(survivor, tmp_path) == "snapshot"
    assert "sso" in survivor.documents  # the half-written snapshot was never made current
    persistence.save(rag, tmp_path)  # the next good save also removes the partial directory
    assert len([d for d in tmp_path.glob("snap-*") if d.is_dir()]) == 1


@pytest.mark.parametrize("damage", ["vectors", "version", "count", "pointer"])
def test_damaged_data_raises_instead_of_starting_empty(tmp_path, damage):
    persistence.save(filled(), tmp_path)
    snap = tmp_path / (tmp_path / "CURRENT").read_text()
    if damage == "vectors":
        (snap / "vectors" / "vectors.npy").unlink()
    elif damage == "version":
        manifest = json.loads((snap / "manifest.json").read_text())
        manifest["format_version"] = 99
        (snap / "manifest.json").write_text(json.dumps(manifest))
    elif damage == "count":
        (snap / "chunks.jsonl").write_text((snap / "chunks.jsonl").read_text().splitlines()[0] + "\n")
    else:
        (tmp_path / "CURRENT").write_text("snap-missing")
    with pytest.raises(PersistenceError):
        persistence.load(pipeline(), tmp_path)


def test_load_refuses_a_non_empty_pipeline(tmp_path):
    persistence.save(filled(), tmp_path)
    with pytest.raises(ValueError):
        persistence.load(filled(), tmp_path)


# --- through the API: a restart cycle -------------------------------------------------


def app(tmp_path, seed, dim=256) -> TestClient:
    settings = Settings(data_dir=str(tmp_path / "data"), seed_dir=str(seed))
    return TestClient(create_app(llm=OfflineLLM(), embedder=HashingEmbedder(dim), settings=settings))


@pytest.fixture
def seed(tmp_path):
    folder = tmp_path / "seed"
    folder.mkdir()
    for doc_id, text in DOCS.items():
        (folder / f"{doc_id}.md").write_text(text)
    return folder


def test_api_changes_survive_a_restart_and_seed_runs_once(tmp_path, seed):
    first = app(tmp_path, seed)
    assert first.get("/health").json()["storage"] == {
        "persistent": True,
        "loaded_from": "seed",
        "log_entries": 0,
        "replayed_on_start": 0,
    }
    assert first.delete("/documents/sso").status_code == 204
    added = first.post("/documents", json={"doc_id": "invoices", "text": "Invoices are emailed monthly."})
    assert added.status_code == 201

    second = app(tmp_path, seed)  # same data dir, same seed folder
    health = second.get("/health").json()
    assert health["storage"]["loaded_from"] == "snapshot"
    assert health["storage"]["replayed_on_start"] == 2  # the delete and the add, from the change log
    assert second.get("/documents").json() == {
        "documents": ["invoices", "mobile", "refunds"]
    }  # sso stays deleted
    hits = second.post("/search", json={"query": "when are invoices emailed", "k": 1}).json()
    assert hits[0]["doc_id"] == "invoices"


def test_api_rebuilds_when_the_embedder_changes(tmp_path, seed):
    app(tmp_path, seed).post("/documents", json={"doc_id": "extra", "text": "Extra document."})
    restarted = app(tmp_path, seed, dim=64)
    assert restarted.get("/health").json()["storage"]["loaded_from"] == "rebuilt"
    assert "extra" in restarted.get("/documents").json()["documents"]
    # The rebuilt index was saved, so the next start loads it directly.
    assert app(tmp_path, seed, dim=64).get("/health").json()["storage"]["loaded_from"] == "snapshot"


def test_api_refuses_to_start_on_damaged_data(tmp_path, seed):
    app(tmp_path, seed)
    (tmp_path / "data" / "CURRENT").write_text("snap-gone")
    with pytest.raises(PersistenceError):
        app(tmp_path, seed)


def test_without_a_data_dir_nothing_is_written(tmp_path, seed):
    c = TestClient(
        create_app(llm=OfflineLLM(), embedder=HashingEmbedder(64), settings=Settings(seed_dir=str(seed)))
    )
    assert c.get("/health").json()["storage"]["persistent"] is False
    c.post("/documents", json={"doc_id": "x", "text": "y"})
    assert not any(p.name == "CURRENT" for p in tmp_path.rglob("CURRENT"))


# --- write-ahead change log ------------------------------------------------------------


def opened(tmp_path, compact_every=200, **kw) -> DurableStore:
    store = DurableStore(pipeline(**kw), tmp_path, compact_every=compact_every)
    store.open()
    return store


def log_path(tmp_path):
    return tmp_path / log_name(current_snapshot(tmp_path))


def test_changes_are_logged_not_snapshotted_and_replayed_on_open(tmp_path):
    store = opened(tmp_path)
    for doc_id, text in DOCS.items():
        store.put(doc_id, text, {"team": "support"})
    snapshot = current_snapshot(tmp_path)
    store.put("refunds", "Refunds now take 30 days.")  # replace
    assert store.delete("sso") > 0 and store.delete("missing") == 0  # unknown ids aren't logged
    assert current_snapshot(tmp_path) == snapshot  # no new snapshot: changes went to the log
    assert store.log_entries == 5 and len(log_path(tmp_path).read_text().splitlines()) == 5
    expected = (store.rag.documents, scored(store.rag, "refund days"))
    store.close()

    again = DurableStore(pipeline(), tmp_path)
    assert again.open() == "snapshot" and again.replayed == 5
    assert (again.rag.documents, scored(again.rag, "refund days")) == expected
    assert again.rag.documents["refunds"]["text"] == "Refunds now take 30 days."


def test_torn_final_line_is_dropped_but_corruption_elsewhere_is_refused(tmp_path):
    store = opened(tmp_path)
    store.put("a", "alpha")
    store.put("b", "beta")
    store.close()
    path = log_path(tmp_path)
    lines = path.read_text().splitlines(keepends=True)

    path.write_text(lines[0] + lines[1][: len(lines[1]) // 2])  # crash mid-append
    survivor = DurableStore(pipeline(), tmp_path)
    survivor.open()
    assert set(survivor.rag.documents) == {"a"} and survivor.replayed == 1
    survivor.close()

    tampered = lines[0].replace("alpha", "ALPHA")  # bytes changed, checksum no longer matches
    path.write_text(tampered + lines[1])
    with pytest.raises(PersistenceError, match="line 1"):
        DurableStore(pipeline(), tmp_path).open()


def test_log_is_compacted_into_a_snapshot_at_the_threshold(tmp_path):
    store = opened(tmp_path, compact_every=3)
    store.put("a", "alpha")  # first change: writes the base snapshot, then logs
    first = current_snapshot(tmp_path)
    store.put("b", "beta")
    store.put("c", "gamma")  # third entry -> compaction
    assert current_snapshot(tmp_path) != first and store.log_entries == 0
    assert log_path(tmp_path).read_text() == ""
    snapshot_dirs = [d for d in tmp_path.glob("snap-*") if d.is_dir()]
    assert len(list(tmp_path.glob("*.log.jsonl"))) == 1 and len(snapshot_dirs) == 1
    store.put("d", "delta")
    store.close()
    again = DurableStore(pipeline(), tmp_path, compact_every=3)
    again.open()
    assert set(again.rag.documents) == {"a", "b", "c", "d"} and again.replayed == 1


def test_long_log_is_compacted_on_open(tmp_path):
    store = opened(tmp_path, compact_every=100)
    for i in range(5):
        store.put(f"d{i}", f"document {i}")
    store.close()
    again = DurableStore(pipeline(), tmp_path, compact_every=3)  # threshold lowered since
    again.open()
    assert again.replayed == 5 and again.log_entries == 0 and log_path(tmp_path).read_text() == ""


def test_log_is_replayed_on_top_of_a_rebuild(tmp_path):
    store = opened(tmp_path)
    store.put("a", "alpha")
    store.put("b", "beta")
    store.delete("a")
    store.close()
    other = DurableStore(pipeline(dim=64), tmp_path)  # different embedder: rebuild
    assert other.open() == "rebuilt"
    assert set(other.rag.documents) == {"b"} and other.rag.retriever.store.dim == 64
    assert other.log_entries == 0  # rebuilt index was checkpointed


def test_crash_between_log_and_apply_is_recovered(tmp_path, monkeypatch):
    store = opened(tmp_path)
    store.put("a", "alpha")

    def crash(*args, **kwargs):
        raise RuntimeError("process killed")

    monkeypatch.setattr(store, "_apply", crash)
    with pytest.raises(RuntimeError):
        store.put("b", "beta")  # logged and fsync'd, but never applied in memory
    store.close()
    again = DurableStore(pipeline(), tmp_path)
    again.open()
    assert set(again.rag.documents) == {"a", "b"}  # the logged change is not lost


def test_api_compacts_and_reports_the_log(tmp_path, seed):
    settings = Settings(data_dir=str(tmp_path / "data"), seed_dir=str(seed), compact_every=2)
    c = TestClient(create_app(llm=OfflineLLM(), embedder=HashingEmbedder(64), settings=settings))
    c.post("/documents", json={"doc_id": "one", "text": "first"})
    assert c.get("/health").json()["storage"]["log_entries"] == 1
    c.post("/documents", json={"doc_id": "two", "text": "second"})
    assert c.get("/health").json()["storage"]["log_entries"] == 0  # compacted

import json

import pytest
from fastapi.testclient import TestClient

from ailab.api import Settings, create_app
from ailab.api.offline import OfflineLLM
from ailab.llm import ScriptedLLM
from ailab.rag import HashingEmbedder, RAGPipeline, persistence
from ailab.rag.persistence import PersistenceError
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
    snaps = list(tmp_path.glob("snap-*"))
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
    assert len(list(tmp_path.glob("snap-*"))) == 1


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
    assert first.get("/health").json()["storage"] == {"persistent": True, "loaded_from": "seed"}
    assert first.delete("/documents/sso").status_code == 204
    added = first.post("/documents", json={"doc_id": "invoices", "text": "Invoices are emailed monthly."})
    assert added.status_code == 201

    second = app(tmp_path, seed)  # same data dir, same seed folder
    health = second.get("/health").json()
    assert health["storage"]["loaded_from"] == "snapshot"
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
    assert c.get("/health").json()["storage"] == {"persistent": False, "loaded_from": "seed"}
    c.post("/documents", json={"doc_id": "x", "text": "y"})
    assert not any(p.name == "CURRENT" for p in tmp_path.rglob("CURRENT"))

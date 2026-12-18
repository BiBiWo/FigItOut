import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from corecoder.rag.embeddings import OfflineHashEmbedding
from corecoder.rag.index import KnowledgeBase


def chunk(identifier, text, doc_id="paper-a", order=0):
    return {
        "chunk_id": identifier,
        "doc_id": doc_id,
        "title": doc_id,
        "section": "Methods",
        "text": text,
        "paragraph_ids": [f"{doc_id}:p{order}"],
        "source": "test://paper",
        "source_version": "v1",
        "order": order,
        "token_count": len(text.split()),
        "page": None,
    }


class CountingEmbedding(OfflineHashEmbedding):
    batch_size = 1

    def __init__(self):
        super().__init__()
        self.calls = 0
        self.fail_at = None

    def embed(self, texts):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("simulated service interruption")
        return super().embed(texts)


def test_cache_reload_scope_neighbors_and_metadata(tmp_path):
    embedder = CountingEmbedding()
    kb = KnowledgeBase(tmp_path, embedder)
    rows = [
        chunk("a1", "neural retrieval", order=0),
        chunk("a2", "training context", order=1),
        chunk("b1", "neural retrieval retrieval", doc_id="paper-b"),
    ]
    first = kb.build(rows)
    assert first["embedded"] == 3 and first["cache_hits"] == 0
    second = kb.build(rows)
    assert second["cache_hits"] == 3 and second["embedded"] == 0
    assert embedder.calls == 3
    reopened = KnowledgeBase(tmp_path, CountingEmbedding())
    assert reopened.read("a1")["paragraph_ids"] == ["paper-a:p0"]
    assert [row["chunk_id"] for row in reopened.neighbors("a1")] == ["a1", "a2"]
    assert len(reopened.list_documents()) == 2
    for mode in ["bm25", "dense", "hybrid"]:
        result = reopened.search("retrieval", doc_id="paper-a", mode=mode)
        assert result and all(row["doc_id"] == "paper-a" for row in result)
    assert reopened.search("retrieval", doc_id="does-not-exist") == []


def test_failed_embedding_rebuild_preserves_previous_generation_and_resumes(tmp_path):
    embedding = CountingEmbedding()
    kb = KnowledgeBase(tmp_path, embedding)
    kb.build([chunk("old", "initial evidence")])
    old_pointer = (tmp_path / "CURRENT").read_text()
    embedding.fail_at = embedding.calls + 2
    new_rows = [chunk("new1", "new document alpha"), chunk("new2", "new document beta", order=1)]
    with pytest.raises(RuntimeError, match="interruption"):
        kb.build(new_rows)
    assert (tmp_path / "CURRENT").read_text() == old_pointer
    assert KnowledgeBase(tmp_path, CountingEmbedding()).read("old") is not None
    embedding.fail_at = None
    recovered = kb.build(new_rows)
    assert recovered["cache_hits"] == 1 and recovered["embedded"] == 1
    assert kb.read("old") is None and kb.read("new2")


def test_failed_index_publish_preserves_old_generation(tmp_path, monkeypatch):
    import corecoder.rag.index as index_module

    kb = KnowledgeBase(tmp_path, CountingEmbedding())
    kb.build([chunk("old", "original evidence")])
    pointer = (tmp_path / "CURRENT").read_text()
    monkeypatch.setattr(index_module.faiss, "write_index", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        kb.build([chunk("new", "replacement evidence")])
    assert (tmp_path / "CURRENT").read_text() == pointer
    assert KnowledgeBase(tmp_path, CountingEmbedding()).read("old")
    assert len(list((tmp_path / "generations").iterdir())) == 1


@pytest.mark.parametrize("filename", ["vectors.faiss", "chunks.sqlite3"])
def test_corrupt_generation_is_rejected(tmp_path, filename):
    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding())
    kb.build([chunk("a", "evidence")])
    directory = tmp_path / "generations" / kb.manifest["generation"]
    with (directory / filename).open("ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(ValueError, match="integrity"):
        KnowledgeBase(tmp_path, OfflineHashEmbedding())


def test_model_change_is_rejected(tmp_path):
    KnowledgeBase(tmp_path, OfflineHashEmbedding(256)).build([chunk("a", "evidence")])
    with pytest.raises(ValueError, match="configuration"):
        KnowledgeBase(tmp_path, OfflineHashEmbedding(128))


def test_bad_pointer_cannot_traverse_filesystem(tmp_path):
    (tmp_path / "CURRENT").write_text("../../outside")
    with pytest.raises(ValueError, match="pointer"):
        KnowledgeBase(tmp_path, OfflineHashEmbedding())


def test_cache_corruption_is_reembedded(tmp_path):
    embedding = CountingEmbedding()
    kb = KnowledgeBase(tmp_path, embedding)
    rows = [chunk("a", "test evidence")]
    kb.build(rows)
    with sqlite3.connect(kb.cache_path) as connection:
        connection.execute("UPDATE embeddings SET vector=?", (b"bad",))
    result = kb.build(rows)
    assert result["embedded"] == 1 and result["cache_hits"] == 0


def test_small_corpus_bm25_is_positive_and_unmatched_returns_empty(tmp_path):
    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding())
    kb.build([chunk("a", "retrieval retrieval transformer")])
    assert kb.search("retrieval", mode="bm25")[0]["score"] > 0
    assert kb.search("unrelated", mode="bm25") == []


def test_chinese_lexical_retrieval(tmp_path):
    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding())
    kb.build([chunk("a", "向量检索能够查找相关文档。"), chunk("b", "今天有雨。", order=1)])
    assert kb.search("检索", mode="bm25")[0]["chunk_id"] == "a"


def test_concurrent_reads_and_returned_objects_are_isolated(tmp_path):
    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding())
    kb.build([chunk("a", "retrieval evidence")])
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: kb.search("evidence"), range(8)))
    assert all(result[0]["chunk_id"] == "a" for result in results)
    results[0][0]["paragraph_ids"].append("wrong")
    assert kb.read("a")["paragraph_ids"] == ["paper-a:p0"]


def test_query_embedding_method_used(tmp_path):
    embedding = CountingEmbedding()
    queried = []

    def query(text):
        queried.append(text)
        return embedding.embed([text])[0]

    embedding.embed_query = query
    kb = KnowledgeBase(tmp_path, embedding)
    kb.build([chunk("a", "evidence")])
    kb.search("question", mode="dense")
    assert queried == ["question"]


@pytest.mark.parametrize(
    "rows", [[], [chunk("a", "")], [chunk("a", "one"), chunk("a", "two", order=1)], [chunk("a", "one"), chunk("b", "two")]]
)
def test_invalid_build_inputs_do_not_publish(tmp_path, rows):
    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding())
    with pytest.raises(ValueError):
        kb.build(rows)
    assert not (tmp_path / "CURRENT").exists()


def test_empty_kb_and_invalid_search_are_explicit(tmp_path):
    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding())
    with pytest.raises(ValueError, match="ingest"):
        kb.search("test")
    kb.build([chunk("a", "evidence")])
    for kwargs in [{"query": ""}, {"query": "a", "top_k": 0}, {"query": "a", "mode": "unknown"}]:
        with pytest.raises(ValueError):
            kb.search(**kwargs)


def test_scoped_rankers_are_reused_until_a_new_index_is_published(tmp_path, monkeypatch):
    from corecoder.rag import index

    kb = KnowledgeBase(tmp_path, CountingEmbedding())
    kb.build([chunk("a", "original text"), chunk("b", "original result", doc_id="paper-b")])
    created = []
    for module, name in [(index, "BM25Okapi"), (index.faiss, "IndexFlatIP")]:
        original = getattr(module, name)

        def counted(*args, factory=original, key=name):
            created.append(key)
            return factory(*args)

        monkeypatch.setattr(module, name, counted)
    for _ in range(3):
        assert {r["chunk_id"] for r in kb.search("original")} == {"a", "b"}
        assert [r["chunk_id"] for r in kb.search("original", doc_id="paper-a")] == ["a"]
    assert created.count("BM25Okapi") == 2
    assert created.count("IndexFlatIP") == 1
    kb.build([chunk("c", "fresh result"), chunk("d", "new result", doc_id="paper-b")])
    assert not kb.search("original", mode="bm25")
    assert [r["chunk_id"] for r in kb.search("fresh", doc_id="paper-a")] == ["c"]
    assert created.count("BM25Okapi") == 4 and created.count("IndexFlatIP") == 3

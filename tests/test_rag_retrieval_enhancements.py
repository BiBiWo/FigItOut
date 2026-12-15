import json
import threading
from types import SimpleNamespace

import pytest

from corecoder.rag.contextual import generate_contexts, retrieval_texts
from corecoder.rag.documents import Document, Paragraph
from corecoder.rag.embeddings import OfflineHashEmbedding
from corecoder.rag.index import KnowledgeBase
from corecoder.rag.reranking import CrossEncoderReranker


def rows():
    return [
        {
            "chunk_id": c,
            "doc_id": "d",
            "title": "Paper",
            "section": "Experiments",
            "text": text,
            "paragraph_ids": [c],
            "source_version": "v1",
            "source": "test://d",
            "order": i,
            "token_count": 3,
        }
        for i, (c, text) in enumerate([("a", "VQA dataset"), ("b", "neural module")])
    ]


def test_enhanced_index_reopens_and_read_is_original(tmp_path):
    records = rows()
    texts = retrieval_texts(records)
    texts["b"] += " geographical GeoQA question answering"
    embedder = OfflineHashEmbedding()
    kb = KnowledgeBase(tmp_path, embedder)
    kb.build(records, texts, {"kind": "contextual"})
    reopened = KnowledgeBase(tmp_path, embedder)
    assert reopened.search("GeoQA", mode="bm25")[0]["chunk_id"] == "b"
    assert reopened.read("b") == records[1]
    assert "GeoQA" not in reopened.read("b")["text"]
    assert reopened.manifest["retrieval_profile"]["kind"] == "contextual"
    assert reopened.build(records, texts)["cache_hits"] == 2


def test_incomplete_context_and_stale_sources_rejected():
    records = rows()
    with pytest.raises(ValueError, match="All source chunks"):
        retrieval_texts(records, {})
    with pytest.raises(ValueError, match="stale"):
        retrieval_texts(records, {r["chunk_id"]: {"source_version": "old", "context": "desc"} for r in records})


def test_invalid_text_mapping_keeps_previous_index(tmp_path):
    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding())
    kb.build(rows())
    generation = kb.manifest["generation"]
    with pytest.raises(ValueError, match="every chunk"):
        kb.build(rows(), {"a": "incomplete"})
    assert KnowledgeBase(tmp_path, OfflineHashEmbedding()).manifest["generation"] == generation


def test_reranker_reorders_and_never_changes_originals(tmp_path):
    class Reranker:
        fingerprint = "test-reranker"

        def score(self, query, texts):
            return [10 if "neural" in text else 0 for text in texts]

    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding(), reranker=Reranker())
    kb.build(rows())
    hits = kb.search("dataset neural", mode="bm25")
    assert hits[0]["chunk_id"] == "b"
    assert hits[0]["reranker_fingerprint"] == "test-reranker"
    assert "reranker_fingerprint" not in kb.read("b")
    assert "retrieval_score" not in kb.search("dataset neural", mode="bm25", rerank=False)[0]


def test_invalid_reranker_score_and_config_rejected(tmp_path):
    bad = SimpleNamespace(score=lambda query, texts: [float("nan")] * len(texts), fingerprint="bad")
    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding(), reranker=bad)
    kb.build(rows())
    with pytest.raises(ValueError, match="invalid scores"):
        kb.search("neural")
    with pytest.raises(ValueError, match="candidate_k"):
        kb.search("neural", candidate_k=True)
    with pytest.raises(ValueError, match="rerank_candidates"):
        KnowledgeBase(tmp_path, OfflineHashEmbedding(), rerank_candidates=0)


def fake_client(calls, malformed=False):
    def create(**kwargs):
        payload = json.loads(kwargs["messages"][1]["content"])
        calls.append(payload)
        contexts = [
            {"chunk_id": c["chunk_id"], "context": "This experimental section describes the dataset used by the paper."}
            for c in payload["chunks"]
        ]
        if malformed:
            contexts = []
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"contexts": contexts})))], usage=None
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_context_cache_reuse_and_model_invalidation(tmp_path):
    records = rows()
    doc = Document("d", "Paper", "test://d", "v1", [Paragraph("a", "Experiments", "VQA dataset")])
    calls = []
    client = fake_client(calls)
    contexts, report = generate_contexts([doc], records, tmp_path / "cache.sqlite", client, "m1", "endpoint")
    assert report["complete"] and len(calls) == 1
    assert set(contexts) == {"a", "b"}
    _, report = generate_contexts([doc], records, tmp_path / "cache.sqlite", client, "m1", "endpoint")
    assert report["cached"] == 2 and report["new_requests"] == 0 and len(calls) == 1
    generate_contexts([doc], records, tmp_path / "cache.sqlite", client, "m2", "endpoint")
    assert len(calls) == 2
    assert "expected_points" not in json.dumps(calls)


def test_failed_context_requests_are_recorded_not_published(tmp_path):
    doc = Document("d", "Paper", "test://d", "v1", [Paragraph("a", "Experiments", "VQA dataset")])
    contexts, report = generate_contexts(
        [doc], rows(), tmp_path / "cache.sqlite", fake_client([], malformed=True), "m1", "endpoint"
    )
    assert not contexts and not report["complete"]
    assert report["attempts"][0]["status"] == "failed"
    with pytest.raises(ValueError, match="before publishing"):
        retrieval_texts(rows(), contexts)


@pytest.mark.parametrize("decode_expands", [False, True])
def test_long_reranker_inputs_have_windows_and_query_limit(decode_expands):
    class Tokenizer:
        def encode(self, text, **kwargs):
            return text.split()

        def decode(self, tokens, **kwargs):
            return ("fragment " if decode_expands else "") + " ".join(tokens)

        def num_special_tokens_to_add(self, **kwargs):
            return 3

    captured = []

    def predict(pairs, **kwargs):
        captured.extend(pairs)
        return [float("TAIL" in text) for _, text in pairs]

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = SimpleNamespace(tokenizer=Tokenizer(), predict=predict)
    reranker._lock = threading.Lock()
    result = reranker.score("question " * 200, ["body " * 1000 + "TAIL", "short text"])
    assert result == [1, 0]
    assert reranker.last_usage["windows"] > 2
    assert reranker.last_usage["query_truncated"]
    assert all(len(q.split()) + len(t.split()) + 3 <= 512 for q, t in captured)


def test_transient_retry_and_request_budget(tmp_path, monkeypatch):
    import corecoder.rag.contextual as module

    monkeypatch.setattr(module.time, "sleep", lambda delay: None)
    doc = Document("d", "Paper", "test://d", "v1", [Paragraph("a", "Experiments", "VQA dataset")])
    valid = fake_client([])
    calls = []
    timeout_error = type("APITimeoutError", (Exception,), {})

    def create(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise timeout_error("private provider details")
        return valid.chat.completions.create(**kwargs)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    _, report = generate_contexts([doc], rows(), tmp_path / "retry.sqlite", client, "m", "url", max_requests=2)
    assert report["complete"] and report["new_requests"] == 2
    assert [a["status"] for a in report["attempts"]] == ["failed", "ok"]
    assert "private provider details" not in json.dumps(report)
    calls.clear()
    _, limited = generate_contexts([doc], rows(), tmp_path / "limit.sqlite", client, "m", "url", max_requests=1)
    assert not limited["complete"] and limited["new_requests"] == 1


def test_index_profile_can_enable_reranker_and_explicit_off_wins(tmp_path, monkeypatch):
    from corecoder.rag.config import make_reranker

    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding())
    kb.build(rows(), retrieval_profile={"kind": "original", "default_reranker": "test-model"})
    monkeypatch.setattr("corecoder.rag.reranking.CrossEncoderReranker", lambda model, revision: (model, revision))
    assert make_reranker({}, tmp_path) == ("test-model", None)
    assert make_reranker({"EVIDENCEDESK_RERANKER": "off"}, tmp_path) is None
    assert make_reranker({}, tmp_path / "absent") is None


def test_context_review_is_version_bound_and_preserves_generated_cache():
    from corecoder.rag.contextual import _hash, apply_context_reviews

    original = {"a": {"context": "overstated", "source_version": "v1"}}
    change = {
        "a": {
            "context": "qualified",
            "source_version": "v1",
            "original_context_sha256": _hash("overstated"),
            "reason": "source qualifier",
        }
    }
    corrected = apply_context_reviews(original, change)
    assert original["a"]["context"] == "overstated"
    assert corrected["a"]["context"] == "qualified"
    assert corrected["a"]["generated_context"] == "overstated"
    assert not corrected["a"]["review"]["human_reviewed"]
    with pytest.raises(ValueError, match="stale"):
        apply_context_reviews(corrected, change)


def test_index_reranker_revision_precedence(tmp_path, monkeypatch):
    from corecoder.rag.config import make_reranker

    kb = KnowledgeBase(tmp_path, OfflineHashEmbedding())
    kb.build(
        rows(), retrieval_profile={"kind": "original", "default_reranker": "stored-model", "default_reranker_revision": "a" * 40}
    )
    monkeypatch.setattr("corecoder.rag.reranking.CrossEncoderReranker", lambda model, revision: (model, revision))
    assert make_reranker({}, tmp_path) == ("stored-model", "a" * 40)
    assert make_reranker({"EVIDENCEDESK_RERANKER_REVISION": "b" * 40}, tmp_path) == ("stored-model", "b" * 40)
    assert make_reranker({"EVIDENCEDESK_RERANKER": "explicit-model"}, tmp_path) == ("explicit-model", None)
    assert make_reranker({"EVIDENCEDESK_RERANKER": "explicit-model", "EVIDENCEDESK_RERANKER_REVISION": "c" * 40}, tmp_path) == (
        "explicit-model",
        "c" * 40,
    )
    assert make_reranker({"EVIDENCEDESK_RERANKER": "off"}, tmp_path) is None

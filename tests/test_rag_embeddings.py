import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from openai import BadRequestError, OpenAI, _base_client

httpx = getattr(_base_client, "httpx", None) or _base_client.httpx2

from corecoder.rag.embeddings import APIEmbedding, LocalEmbedding, OfflineHashEmbedding, _resolve_model_revision, validate_vectors


def api_with_transport(handler, **kwargs):
    adapter = APIEmbedding(api_key="test-not-a-real-key", model="example-embedding", **kwargs)
    adapter.client = OpenAI(
        api_key="test-not-a-real-key",
        base_url="https://example.invalid/v1",
        max_retries=kwargs.get("max_retries", 0),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return adapter


def test_api_batches_sorts_rows_and_records_usage():
    batches = []

    def handle(request):
        body = json.loads(request.content)
        batches.append(body)
        return httpx.Response(
            200,
            json={
                "data": [{"index": i, "embedding": [i + 1.0, 2.0]} for i in reversed(range(len(body["input"])))],
                "model": "example-embedding",
                "object": "list",
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            },
        )

    adapter = api_with_transport(handle, batch_size=2, dimensions=2)
    assert adapter.embed(["a", "b", "c"]) == [[1.0, 2.0], [2.0, 2.0], [1.0, 2.0]]
    assert [len(body["input"]) for body in batches] == [2, 1]
    assert all(body["dimensions"] == 2 and body["encoding_format"] == "float" for body in batches)
    assert adapter.usage["input_tokens"] == 14
    assert adapter.usage["logical_requests"] == 2


def test_api_missing_usage_is_unknown_not_free():
    adapter = api_with_transport(
        lambda _: httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0, 1.0]}],
                "model": "example-embedding",
                "object": "list",
            },
        )
    )
    adapter.embed(["text"])
    assert adapter.usage["unknown_usage_responses"] == 1


def test_api_bad_request_does_not_retry():
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(400, json={"error": {"message": "bad model", "type": "invalid_request_error"}})

    adapter = api_with_transport(handle, max_retries=2)
    with pytest.raises(BadRequestError):
        adapter.embed(["text"])
    assert len(calls) == 1


def test_api_retries_transient_response():
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "busy"}})
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0, 2.0]}],
                "model": "example-embedding",
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    adapter = api_with_transport(handle, max_retries=1)
    assert adapter.embed(["text"]) == [[1.0, 2.0]]
    assert len(calls) == 2
    assert adapter.usage["logical_requests"] == 1


def test_api_duplicate_indices_rejected():
    adapter = api_with_transport(
        lambda _: httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}],
                "model": "example-embedding",
                "object": "list",
            },
        )
    )
    with pytest.raises(ValueError, match="duplicate"):
        adapter.embed(["one", "two"])


@pytest.mark.parametrize(
    "vectors,count,dimension",
    [
        ([[0.0, 0.0]], 1, 2),
        ([[float("nan"), 1]], 1, 2),
        ([[float("inf"), 1]], 1, 2),
        ([[1.0]], 2, 1),
        ([[1.0]], 1, 2),
    ],
)
def test_bad_vectors_rejected(vectors, count, dimension):
    with pytest.raises(ValueError):
        validate_vectors(vectors, count, dimension)


def test_fingerprint_excludes_secret_and_changes_with_model():
    a = APIEmbedding(api_key="secret-a", model="a", dimensions=2)
    b = APIEmbedding(api_key="secret-b", model="a", dimensions=2)
    c = APIEmbedding(api_key="secret-a", model="b", dimensions=2)
    assert a.fingerprint == b.fingerprint != c.fingerprint
    assert "secret" not in a.fingerprint


def test_hash_embeddings_are_deterministic_and_explicitly_test_only():
    a, b = OfflineHashEmbedding(), OfflineHashEmbedding()
    assert a.embed(["检索 retrieval"]) == b.embed(["检索 retrieval"])
    assert "test-only" in a.fingerprint
    with pytest.raises(ValueError):
        a.embed([""])


def test_local_windows_keep_all_tokens_and_prefix_only_query(monkeypatch):
    torch = pytest.importorskip("torch")

    class Tokenizer:
        def num_special_tokens_to_add(self, pair=False):
            return 2

        def encode(self, text, **kwargs):
            return [int(word) if word.isdigit() else 10 for word in text.split()]

        def __call__(self, text, max_length, **kwargs):
            ids = self.encode(text)
            parts = [ids[start : start + max_length - 2] for start in range(0, len(ids), max_length - 2)]
            return {
                "input_ids": [[101, *part, 102] for part in parts],
                "attention_mask": [[1] * (len(part) + 2) for part in parts],
                "special_tokens_mask": [[1, *([0] * len(part)), 1] for part in parts],
            }

        def pad(self, windows, **kwargs):
            width = max(len(row["input_ids"]) for row in windows)
            return {
                name: torch.tensor([row[name] + [0] * (width - len(row[name])) for row in windows])
                for name in ("input_ids", "attention_mask")
            }

    class Encoder:
        tokenizer = Tokenizer()
        max_seq_length = 5
        device = "cpu"

        def __init__(self, *args, **kwargs):
            self.seen = []

        def eval(self):
            return self

        def __iter__(self):
            return iter([])

        def __call__(self, features):
            values = []
            for row, mask in zip(features["input_ids"], features["attention_mask"]):
                ids = row[mask.bool()].tolist()[1:-1]
                self.seen.extend(ids)
                values.append([sum(ids) / len(ids), 1.0])
            return {"sentence_embedding": torch.tensor(values)}

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Encoder))
    monkeypatch.setattr("corecoder.rag.embeddings._resolve_model_revision", lambda *args: "1" * 40)
    embedding = LocalEmbedding(batch_size=2)
    result = np.asarray(embedding.embed(["1 2 3 4 5 6 7"]))[0]
    assert embedding.encoder.seen == [1, 2, 3, 4, 5, 6, 7]
    assert np.allclose(result, np.array([4, 1]) / np.linalg.norm([4, 1]))
    assert embedding.usage["windows"] == 3
    embedding.encoder.seen.clear()
    embedding.embed_query("8")
    assert embedding.encoder.seen[-1] == 8
    assert embedding.encoder.seen[0] == 10
    assert embedding.usage["api_calls"] == 0


def test_resolve_revision_from_public_hub_cache_without_private_config(monkeypatch):
    import huggingface_hub

    commit = "a" * 40
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda *args, **kwargs: f"/cache/models--BAAI--bge/snapshots/{commit}/config.json",
    )
    monkeypatch.setattr(
        huggingface_hub,
        "model_info",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cache must not require network")),
    )
    assert _resolve_model_revision("BAAI/bge", None) == commit


def test_local_model_fingerprint_tracks_weight_content(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"bert"}')
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"first weights")
    first = _resolve_model_revision(str(tmp_path), None)
    weights.write_bytes(b"changed weights")
    assert first != _resolve_model_revision(str(tmp_path), None)

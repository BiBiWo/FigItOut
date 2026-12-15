"""Embedding adapters. Local inference is real; hashing is only an offline test fixture."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

import numpy as np
from openai import OpenAI


def tokenize(text: str) -> list[str]:
    """English words and CJK characters/bigrams, without a heavyweight segmenter."""
    # shortcut: CJK character/bigram matching; use a language tokenizer if retrieval evaluation warrants it.
    tokens = re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]", text.lower())
    for run in re.findall(r"[\u3400-\u9fff]{2,}", text):
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def _fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _resolve_model_revision(model: str, revision: str | None) -> str:
    """Use immutable Hub revisions, or content hashes for a local model directory."""
    directory = Path(model).expanduser()
    if directory.is_dir():
        checksum = hashlib.sha256()
        files = [
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix
            in {
                ".json",
                ".txt",
                ".model",
                ".vocab",
                ".safetensors",
                ".bin",
                ".tiktoken",
            }
        ]
        if not files:
            raise ValueError("Local model directory contains no model assets")
        for path in sorted(files):
            checksum.update(str(path.relative_to(directory)).encode())
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    checksum.update(block)
        return "local-files:" + checksum.hexdigest()
    if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    from huggingface_hub import model_info, try_to_load_from_cache

    cached = try_to_load_from_cache(model, "config.json", revision=revision or "main")
    if isinstance(cached, str):
        parts = Path(cached).parts
        for i, part in enumerate(parts[:-1]):
            if part == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", parts[i + 1]):
                return parts[i + 1]
    resolved = model_info(model, revision=revision).sha
    if not resolved or not re.fullmatch(r"[0-9a-f]{40}", resolved):
        raise ValueError("Could not resolve an immutable model revision")
    return resolved


def validate_vectors(vectors, count: int, dimensions: int | None = None) -> np.ndarray:
    try:
        array = np.asarray(vectors, dtype=np.float32)
    except (ValueError, TypeError) as exc:
        raise ValueError("Embedding response is not a numeric matrix") from exc
    if array.ndim != 2 or array.shape[0] != count or array.shape[1] == 0:
        raise ValueError("Embedding response count or shape does not match the request")
    if dimensions is not None and array.shape[1] != dimensions:
        raise ValueError("Embedding dimension changed; rebuild with the correct model configuration")
    if not np.isfinite(array).all() or (np.linalg.norm(array, axis=1) == 0).any():
        raise ValueError("Embedding contains non-finite or zero-length vectors")
    return np.ascontiguousarray(array)


class APIEmbedding:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        dimensions: int | None = None,
        timeout: float = 30,
        max_retries: int = 2,
        batch_size: int = 10,
    ):
        if not api_key or not model or batch_size < 1 or timeout <= 0 or max_retries < 0:
            raise ValueError("Embedding requires a key, model, and valid request limits")
        if dimensions is not None and dimensions < 1:
            raise ValueError("dimensions must be positive")
        self.model, self.dimensions, self.batch_size = model, dimensions, batch_size
        # The SDK retries connection errors, 408/409/429/5xx; do not multiply retries in another loop.
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries)
        self.fingerprint = "api:" + _fingerprint(
            {
                "endpoint": str(self.client.base_url),
                "model": model,
                "dimensions": dimensions,
                "encoding": "float",
                "adapter": 1,
            }
        )
        self.usage = {"logical_requests": 0, "responses": 0, "input_tokens": 0, "unknown_usage_responses": 0}
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding input must contain nonempty strings")
        result = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            kwargs = {"model": self.model, "input": batch, "encoding_format": "float"}
            if self.dimensions is not None:
                kwargs["dimensions"] = self.dimensions
            with self._lock:
                self.usage["logical_requests"] += 1
            response = self.client.embeddings.create(**kwargs)
            with self._lock:
                self.usage["responses"] += 1
                usage = getattr(response, "usage", None)
                tokens = getattr(usage, "prompt_tokens", None)
                if isinstance(tokens, int) and tokens >= 0:
                    self.usage["input_tokens"] += tokens
                else:
                    self.usage["unknown_usage_responses"] += 1
            indices = [item.index for item in response.data]
            if sorted(indices) != list(range(len(batch))):
                raise ValueError("Embedding response has missing or duplicate row indices")
            ordered = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
            matrix = validate_vectors(ordered, len(batch), self.dimensions)
            if result and len(result[0]) != matrix.shape[1]:
                raise ValueError("Embedding dimension changed between batches")
            result.extend(matrix.tolist())
        return result

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query])[0]


class OfflineHashEmbedding:
    """Deterministic lexical feature hashing for tests, never a semantic model benchmark."""

    batch_size = 32

    def __init__(self, dimensions: int = 256):
        if dimensions < 8:
            raise ValueError("Use at least eight dimensions")
        self.dimensions = dimensions
        self.fingerprint = f"offline-hash-test-only:v1:{dimensions}"
        self.usage = {"texts": 0, "api_calls": 0}

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Embedding input must contain nonempty strings")
            vector = np.zeros(self.dimensions, dtype=np.float32)
            for word in tokenize(text) or [text]:
                value = hashlib.sha256(word.encode()).digest()
                vector[int.from_bytes(value[:4], "big") % self.dimensions] += 1 if value[4] & 1 else -1
            if not np.any(vector):
                vector[0] = 1
            vectors.append(vector.tolist())
        self.usage["texts"] += len(texts)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query])[0]


class LocalEmbedding:
    """BGE on CPU/GPU; long inputs are encoded in full through token-ID windows."""

    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(
        self, model: str = "BAAI/bge-small-en-v1.5", device: str = "cpu", revision: str | None = None, batch_size: int = 32
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        from sentence_transformers import SentenceTransformer

        self.model_name, self.batch_size = model, batch_size
        self.revision = _resolve_model_revision(model, revision)
        pinned = None if self.revision.startswith("local-files:") else self.revision
        self.encoder = SentenceTransformer(model, device=device, revision=pinned, trust_remote_code=False)
        self.encoder.eval()
        self.tokenizer = self.encoder.tokenizer
        self.max_length = int(self.encoder.max_seq_length)
        self.window_size = self.max_length - self.tokenizer.num_special_tokens_to_add(pair=False)
        if self.window_size < 1:
            raise ValueError("Model has no usable token window")
        pooling = []
        for module in self.encoder:
            if hasattr(module, "get_config_dict"):
                pooling.append({"type": type(module).__name__, "config": module.get_config_dict()})
        self.fingerprint = "local:" + _fingerprint(
            {
                "model": model,
                "revision": self.revision,
                "modules": pooling,
                "max_length": self.max_length,
                "document_prefix": "",
                "query_prefix": self.QUERY_INSTRUCTION,
                "long_input": "token-id-windows-length-weighted-mean-l2-v1",
            }
        )
        self.usage = {"texts": 0, "input_tokens": 0, "windows": 0, "api_calls": 0}
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding input must contain nonempty strings")
        import torch

        with self._lock, torch.inference_mode():
            windows, owners, weights = [], [], []
            token_count = 0
            for owner, text in enumerate(texts):
                ids = self.tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
                if not ids:
                    raise ValueError("Input produced no tokens")
                token_count += len(ids)
                encoded = self.tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_overflowing_tokens=True,
                    stride=0,
                    return_attention_mask=True,
                    return_special_tokens_mask=True,
                )
                document_weights = []
                for position, window_ids in enumerate(encoded["input_ids"]):
                    if not isinstance(window_ids, list) or len(window_ids) > self.max_length:
                        raise ValueError("Tokenizer must return bounded overflow windows")
                    windows.append(
                        {
                            name: encoded[name][position]
                            for name in ("input_ids", "attention_mask", "token_type_ids")
                            if name in encoded
                        }
                    )
                    owners.append(owner)
                    weight = sum(value == 0 for value in encoded["special_tokens_mask"][position])
                    document_weights.append(weight)
                    weights.append(weight)
                if sum(document_weights) != len(ids):
                    raise ValueError("Tokenizer overflow windows lost or duplicated input tokens")
            collected = []
            for start in range(0, len(windows), self.batch_size):
                features = self.tokenizer.pad(windows[start : start + self.batch_size], padding=True, return_tensors="pt")
                features = {name: value.to(self.encoder.device) for name, value in features.items()}
                output = self.encoder(features)["sentence_embedding"]
                collected.extend(output.detach().float().cpu().numpy())
            matrix = validate_vectors(collected, len(windows))
            result = np.zeros((len(texts), matrix.shape[1]), dtype=np.float32)
            for vector, owner, weight in zip(matrix, owners, weights):
                result[owner] += vector * weight
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("Local model returned invalid pooled vectors")
            result /= norms
            self.usage["texts"] += len(texts)
            self.usage["input_tokens"] += token_count
            self.usage["windows"] += len(windows)
            return result.tolist()

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        return self.embed([self.QUERY_INSTRUCTION + query])[0]

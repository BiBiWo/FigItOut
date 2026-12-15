"""CPU Cross-Encoder reranking, with windows so long originals are not dropped."""

from __future__ import annotations

import threading

import numpy as np

from .embeddings import _fingerprint, _resolve_model_revision

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class CrossEncoderReranker:
    def __init__(self, model=DEFAULT_MODEL, revision=None):
        from sentence_transformers import CrossEncoder

        self.revision = _resolve_model_revision(model, revision or (DEFAULT_REVISION if model == DEFAULT_MODEL else None))
        self.model = CrossEncoder(model, revision=self.revision, device="cpu", max_length=512)
        self.fingerprint = "cross-encoder:" + _fingerprint(
            {
                "model": model,
                "revision": self.revision,
                "length": 512,
                "query_tokens": 128,
                "window_overlap": 32,
                "pooling": "max",
                "implementation": 2,
            }
        )
        self._lock = threading.Lock()
        self.last_usage = {}

    def score(self, query, texts):
        if not texts:
            return []
        with self._lock:
            tokenizer = self.model.tokenizer
            query_ids = tokenizer.encode(query, add_special_tokens=False)
            query_truncated = len(query_ids) > 128
            query_ids = query_ids[:128]
            query_text = tokenizer.decode(query_ids, skip_special_tokens=True)
            capacity = (
                512 - len(tokenizer.encode(query_text, add_special_tokens=False)) - tokenizer.num_special_tokens_to_add(pair=True)
            )
            pairs, owners = [], []
            for i, text in enumerate(texts):
                ids = tokenizer.encode(text, add_special_tokens=False)
                offset = 0
                while True:
                    end = min(len(ids), offset + capacity)
                    part = tokenizer.decode(ids[offset:end], skip_special_tokens=True)
                    # A window may start inside a WordPiece; decoding can expand its token count.
                    while len(tokenizer.encode(part, add_special_tokens=False)) > capacity:
                        end -= 1
                        if end <= offset:
                            raise ValueError("Reranker tokenizer cannot fit a source window")
                        part = tokenizer.decode(ids[offset:end], skip_special_tokens=True)
                    pairs.append((query_text, part))
                    owners.append(i)
                    if end >= len(ids):
                        break
                    offset = max(offset + 1, end - 32)
            predictions = np.asarray(self.model.predict(pairs, batch_size=16, show_progress_bar=False)).reshape(-1)
            if len(predictions) != len(pairs) or not np.isfinite(predictions).all():
                raise ValueError("Reranker returned invalid scores")
            scores = [float("-inf")] * len(texts)
            for owner, score in zip(owners, predictions):
                scores[owner] = max(scores[owner], float(score))
            self.last_usage = {"candidates": len(texts), "windows": len(pairs), "query_truncated": query_truncated}
            return scores

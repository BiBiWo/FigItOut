"""SQLite metadata/cache and atomically published FAISS generations."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from functools import cached_property
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import tokenize, validate_vectors


def _digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


class IndexNotBuiltError(ValueError):
    """No published generation exists at the selected path."""


@dataclass
class _SearchScope:
    """Lazy ranking data for one document or the full published generation."""

    rows: list[dict]
    positions: list[int] | None
    texts: dict[str, str]
    index: faiss.IndexFlatIP

    @cached_property
    def lexical(self):
        tokens = [tokenize(self.texts[row["chunk_id"]]) for row in self.rows]
        if not any(tokens):
            return None
        scorer = BM25Okapi(tokens)
        # Count each term once per chunk. Positive IDF keeps tiny corpora rankable.
        frequencies = Counter(term for counts in scorer.doc_freqs for term in counts)
        scorer.idf = {term: float(np.log1p((len(tokens) - count + 0.5) / (count + 0.5))) for term, count in frequencies.items()}
        return scorer

    @cached_property
    def vectors(self):
        if self.positions is None:
            return self.index
        scoped = faiss.IndexFlatIP(self.index.d)
        scoped.add(np.vstack([self.index.reconstruct(i) for i in self.positions]))
        return scoped

    def rank_terms(self, query):
        terms = tokenize(query)
        if not terms or self.lexical is None:
            return []
        return sorted(
            ((i, float(score)) for i, score in enumerate(self.lexical.get_scores(terms)) if score > 0),
            key=lambda pair: (-pair[1], self.rows[pair[0]]["chunk_id"]),
        )

    def rank_vector(self, vector):
        vectors = validate_vectors([vector], 1, self.index.d)
        faiss.normalize_L2(vectors)
        scores, positions = self.vectors.search(vectors, len(self.rows))
        return sorted(
            ((int(i), float(score)) for score, i in zip(scores[0], positions[0]) if i >= 0),
            key=lambda pair: (-pair[1], self.rows[pair[0]]["chunk_id"]),
        )


class KnowledgeBase:
    def __init__(self, path: Path, embedder, reranker=None, rerank_candidates=20):
        self.path = Path(path)
        self.embedder = embedder
        if isinstance(rerank_candidates, bool) or not isinstance(rerank_candidates, int) or not 5 <= rerank_candidates <= 100:
            raise ValueError("rerank_candidates must be between 5 and 100")
        self.reranker, self.rerank_candidates = reranker, rerank_candidates
        self._retrieval_texts = {}
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._chunks: list[dict] = []
        self._by_id: dict[str, dict] = {}
        self._index = None
        self._scopes: dict[str | None, _SearchScope] = {}
        self.manifest: dict = {}
        self.cache_path = self.path / "embeddings.sqlite3"
        with sqlite3.connect(self.cache_path) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS embeddings (
                fingerprint TEXT NOT NULL, text_hash TEXT NOT NULL,
                dimensions INTEGER NOT NULL, vector BLOB NOT NULL,
                PRIMARY KEY (fingerprint, text_hash))""")
        if (self.path / "CURRENT").exists():
            self._load()

    @staticmethod
    def require_published(path: Path):
        if not (path / "CURRENT").is_file():
            raise IndexNotBuiltError(f"No index at {path}. Run figitout ingest first and use the same --index path.")

    def _activate(self, rows, texts, index, manifest):
        # Called only after successful publication or verification. Drop all old scopes together.
        self._chunks = rows
        self._retrieval_texts = texts
        self._by_id = {row["chunk_id"]: row for row in rows}
        self._index = index
        self.manifest = manifest
        self._scopes = {None: _SearchScope(rows, None, texts, index)}
        positions = {}
        for i, row in enumerate(rows):
            positions.setdefault(row["doc_id"], []).append(i)
        for doc_id, indices in positions.items():
            self._scopes[doc_id] = (
                self._scopes[None]
                if len(indices) == len(rows)
                else _SearchScope([rows[i] for i in indices], indices, texts, index)
            )

    def _load(self):
        generation = (self.path / "CURRENT").read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{32}", generation):
            raise ValueError("Invalid knowledge-base generation pointer")
        directory = self.path / "generations" / generation
        try:
            manifest = json.loads((directory / "manifest.json").read_text())
            if manifest.get("schema_version") != 1 or manifest.get("generation") != generation:
                raise ValueError("Unsupported or mismatched index manifest")
            if manifest.get("embedding_fingerprint") != self.embedder.fingerprint:
                raise ValueError("Embedding model configuration differs from the stored index; rebuild it")
            for name, field in [("chunks.sqlite3", "metadata_sha256"), ("vectors.faiss", "index_sha256")]:
                if _digest(directory / name) != manifest.get(field):
                    raise ValueError(f"Knowledge-base integrity check failed: {name}")
            with sqlite3.connect(f"file:{directory / 'chunks.sqlite3'}?mode=ro", uri=True) as connection:
                rows = connection.execute("SELECT row_index, data FROM chunks ORDER BY row_index").fetchall()
                has_search_text = connection.execute("SELECT name FROM sqlite_master WHERE name='retrieval_texts'").fetchone()
                search_texts = dict(connection.execute("SELECT chunk_id, text FROM retrieval_texts")) if has_search_text else None
            chunks = [json.loads(data) for _, data in rows]
            if [index for index, _ in rows] != list(range(len(rows))):
                raise ValueError("Chunk rows are not contiguous")
            if len(chunks) != manifest["chunk_count"] or len({row["chunk_id"] for row in chunks}) != len(chunks):
                raise ValueError("Chunk mapping does not match manifest")
            if search_texts is None:
                if manifest.get("retrieval_profile", {}).get("kind", "original") != "original":
                    raise ValueError("Enhanced index is missing its retrieval text")
                search_texts = {row["chunk_id"]: row["text"] for row in chunks}
            if set(search_texts) != {row["chunk_id"] for row in chunks} or any(not t.strip() for t in search_texts.values()):
                raise ValueError("Retrieval text mapping is incomplete")
            index = faiss.read_index(str(directory / "vectors.faiss"))
            if index.ntotal != len(chunks) or index.d != manifest["dimensions"]:
                raise ValueError("Vector count/dimensions do not match metadata")
        except (OSError, sqlite3.Error, KeyError, json.JSONDecodeError, RuntimeError) as exc:
            raise ValueError("Knowledge-base generation is incomplete or corrupt; rebuild it") from exc
        self._activate(chunks, search_texts, index, manifest)

    def build(self, chunks: list, retrieval_texts=None, retrieval_profile=None) -> dict:
        """Publish only after every vector and metadata row is durable and checked.

        Successful embedding batches are cached even if a later batch fails.
        Older generations remain readable after any failed rebuild.
        """
        with self._lock:
            records = [asdict(chunk) if is_dataclass(chunk) else dict(chunk) for chunk in chunks]
            if not records:
                raise ValueError("Cannot build an empty knowledge base")
            seen, positions = set(), set()
            for row in records:
                required = [
                    "chunk_id",
                    "doc_id",
                    "title",
                    "section",
                    "text",
                    "paragraph_ids",
                    "source",
                    "source_version",
                    "order",
                    "token_count",
                ]
                if any(key not in row for key in required):
                    raise ValueError("Chunk metadata is incomplete")
                if not isinstance(row["text"], str) or not row["text"].strip():
                    raise ValueError("Chunks must have nonempty text")
                if not row["chunk_id"] or not row["doc_id"] or row["chunk_id"] in seen:
                    raise ValueError("Chunk/document identifiers must be nonempty and chunk identifiers unique")
                position = (row["doc_id"], row["order"])
                if position in positions or not isinstance(row["order"], int) or row["order"] < 0:
                    raise ValueError("Chunk order must be nonnegative and unique within each document")
                if not isinstance(row["paragraph_ids"], list) or not row["paragraph_ids"]:
                    raise ValueError("Chunk needs original paragraph identifiers")
                seen.add(row["chunk_id"])
                positions.add(position)
            search_texts = {r["chunk_id"]: r["text"] for r in records} if retrieval_texts is None else dict(retrieval_texts)
            if set(search_texts) != seen or any(not isinstance(t, str) or not t.strip() for t in search_texts.values()):
                raise ValueError("Retrieval texts must map every chunk to nonempty search text")
            profile = retrieval_profile or {"kind": "original" if retrieval_texts is None else "custom"}
            hashes = [hashlib.sha256(search_texts[row["chunk_id"]].encode()).hexdigest() for row in records]
            text_by_hash = dict(zip(hashes, (search_texts[row["chunk_id"]] for row in records)))
            vectors, missing = {}, []
            with sqlite3.connect(self.cache_path) as connection:
                for digest, text in text_by_hash.items():
                    cached = connection.execute(
                        "SELECT dimensions, vector FROM embeddings WHERE fingerprint=? AND text_hash=?",
                        (self.embedder.fingerprint, digest),
                    ).fetchone()
                    if cached:
                        dimension, raw = cached
                        try:
                            vector = validate_vectors([np.frombuffer(raw, dtype="<f4")], 1, dimension)[0]
                        except (ValueError, TypeError):
                            connection.execute(
                                "DELETE FROM embeddings WHERE fingerprint=? AND text_hash=?", (self.embedder.fingerprint, digest)
                            )
                            missing.append((digest, text))
                        else:
                            vectors[digest] = vector
                    else:
                        missing.append((digest, text))
            cache_hits = sum(digest in vectors for digest in hashes)
            batch_size = getattr(self.embedder, "batch_size", 10)
            if not isinstance(batch_size, int) or batch_size < 1:
                raise ValueError("Embedding batch size must be positive")
            dimension = len(next(iter(vectors.values()))) if vectors else None
            for start in range(0, len(missing), batch_size):
                batch = missing[start : start + batch_size]
                embedded = validate_vectors(self.embedder.embed([text for _, text in batch]), len(batch), dimension)
                dimension = embedded.shape[1]
                with sqlite3.connect(self.cache_path) as connection:
                    for (digest, _), vector in zip(batch, embedded):
                        connection.execute(
                            "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                            (self.embedder.fingerprint, digest, dimension, vector.astype("<f4").tobytes()),
                        )
                        vectors[digest] = vector
            matrix = validate_vectors([vectors[digest] for digest in hashes], len(records), dimension)
            faiss.normalize_L2(matrix)
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            generation = uuid.uuid4().hex
            directory = self.path / "generations" / generation
            directory.mkdir(parents=True)
            pointer_temp = self.path / f"CURRENT.{generation}.tmp"
            try:
                with sqlite3.connect(directory / "chunks.sqlite3") as connection:
                    connection.execute(
                        "CREATE TABLE chunks (row_index INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, data TEXT NOT NULL)"
                    )
                    connection.execute("CREATE TABLE retrieval_texts (chunk_id TEXT PRIMARY KEY, text TEXT NOT NULL)")
                    connection.executemany("INSERT INTO retrieval_texts VALUES (?, ?)", list(search_texts.items()))
                    connection.executemany(
                        "INSERT INTO chunks VALUES (?, ?, ?)",
                        [
                            (i, row["chunk_id"], json.dumps(row, ensure_ascii=False, sort_keys=True))
                            for i, row in enumerate(records)
                        ],
                    )
                faiss.write_index(index, str(directory / "vectors.faiss"))
                manifest = {
                    "schema_version": 1,
                    "generation": generation,
                    "embedding_fingerprint": self.embedder.fingerprint,
                    "retrieval_profile": profile,
                    "chunk_count": len(records),
                    "dimensions": matrix.shape[1],
                    "metadata_sha256": _digest(directory / "chunks.sqlite3"),
                    "index_sha256": _digest(directory / "vectors.faiss"),
                }
                (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                # Flush files before exposing the new complete generation to another process.
                for name in ("chunks.sqlite3", "vectors.faiss", "manifest.json"):
                    with (directory / name).open("rb") as handle:
                        os.fsync(handle.fileno())
                with pointer_temp.open("w") as handle:
                    handle.write(generation + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(pointer_temp, self.path / "CURRENT")
            except BaseException:
                pointer_temp.unlink(missing_ok=True)
                shutil.rmtree(directory, ignore_errors=True)
                raise
            self._activate(records, search_texts, index, manifest)
            return {
                "chunks": len(records),
                "documents": len({row["doc_id"] for row in records}),
                "embedded": len(missing),
                "cache_hits": cache_hits,
                "dimensions": matrix.shape[1],
                "generation": generation,
            }

    def _require_index(self):
        if self._index is None:
            raise IndexNotBuiltError("Knowledge base has not been built; run ingest first")

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_id: str | None = None,
        mode: str = "hybrid",
        rerank: bool | None = None,
        candidate_k: int | None = None,
    ) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must not be empty")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        if candidate_k is not None and (
            isinstance(candidate_k, bool) or not isinstance(candidate_k, int) or not 5 <= candidate_k <= 100
        ):
            raise ValueError("candidate_k must be between 5 and 100")
        if mode not in {"hybrid", "bm25", "dense"}:
            raise ValueError("mode must be hybrid, bm25, or dense")
        with self._lock:
            self._require_index()
            scope = self._scopes.get(doc_id)
            if scope is None:
                return []
            rows = scope.rows
            lexical = scope.rank_terms(query) if mode != "dense" else []
            dense = []
            if mode != "bm25":
                encode_query = getattr(self.embedder, "embed_query", None)
                vector = encode_query(query) if encode_query else self.embedder.embed([query])[0]
                dense = scope.rank_vector(vector)
            if mode == "bm25":
                ranking = lexical
            elif mode == "dense":
                ranking = dense
            else:
                combined = {}
                candidate_count = max(20, candidate_k if candidate_k is not None else top_k * 4)
                for ranking_part in (lexical[:candidate_count], dense[:candidate_count]):
                    for rank, (i, _) in enumerate(ranking_part, 1):
                        combined[i] = combined.get(i, 0.0) + 1.0 / (60 + rank)
                ranking = sorted(combined.items(), key=lambda pair: (-pair[1], rows[pair[0]]["chunk_id"]))
            use_reranker = self.reranker is not None if rerank is None else rerank
            if use_reranker:
                if self.reranker is None:
                    raise ValueError("Reranking requested but no reranker configured")
                candidates = ranking[: max(top_k, self.rerank_candidates)]
                texts = [self._retrieval_texts[rows[i]["chunk_id"]] for i, _ in candidates]
                scores = self.reranker.score(query, texts)
                if len(scores) != len(candidates) or not np.isfinite(scores).all():
                    raise ValueError("Reranker returned invalid scores")
                ordered = sorted(zip(candidates, scores), key=lambda item: (-item[1], rows[item[0][0]]["chunk_id"]))
                return [
                    json.loads(
                        json.dumps(
                            {
                                **rows[i],
                                "score": float(score),
                                "retrieval_score": original,
                                "reranker_fingerprint": self.reranker.fingerprint,
                            }
                        )
                    )
                    for ((i, original), score) in ordered[:top_k]
                ]
            return [json.loads(json.dumps({**rows[i], "score": score})) for i, score in ranking[:top_k]]

    def document_chunks(self, doc_id: str) -> list[dict]:
        """Return original chunks in source order for bounded paper summaries."""
        with self._lock:
            self._require_index()
            return json.loads(
                json.dumps(
                    sorted(
                        (row for row in self._chunks if row["doc_id"] == doc_id),
                        key=lambda row: row["order"],
                    )
                )
            )

    def read(self, chunk_id: str) -> dict | None:
        with self._lock:
            self._require_index()
            row = self._by_id.get(chunk_id)
            return json.loads(json.dumps(row)) if row else None

    def neighbors(self, chunk_id: str, window: int = 1) -> list[dict]:
        if isinstance(window, bool) or not isinstance(window, int) or not 0 <= window <= 5:
            raise ValueError("window must be between 0 and 5")
        with self._lock:
            self._require_index()
            row = self._by_id.get(chunk_id)
            if row is None:
                return []
            same_document = sorted(
                (item for item in self._chunks if item["doc_id"] == row["doc_id"]), key=lambda item: item["order"]
            )
            position = next(i for i, item in enumerate(same_document) if item["chunk_id"] == chunk_id)
            return json.loads(json.dumps(same_document[max(0, position - window) : position + window + 1]))

    def list_documents(self) -> list[dict]:
        with self._lock:
            self._require_index()
            documents = {}
            for row in self._chunks:
                document = documents.setdefault(
                    row["doc_id"],
                    {
                        "doc_id": row["doc_id"],
                        "title": row["title"],
                        "source": row["source"],
                        "source_version": row["source_version"],
                        "chunks": 0,
                    },
                )
                document["chunks"] += 1
            return list(documents.values())

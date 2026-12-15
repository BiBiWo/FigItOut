"""Explicitly saved research notes, separated from corpus and evaluation labels."""

from __future__ import annotations

import builtins
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .contracts import MemoryNote, SourceCatalog


def current_source_versions(kb: SourceCatalog) -> dict[str, str]:
    """Include raw PDF versions so image-only edits can invalidate source-backed notes."""
    versions = {}
    for doc in kb.list_documents():
        versions[doc["doc_id"]] = doc["source_version"]
        source = Path(doc.get("source", ""))
        if source.suffix.lower() == ".pdf" and source.is_file():
            versions["pdf:" + doc["doc_id"]] = hashlib.sha256(source.read_bytes()).hexdigest()
    return versions


class MemoryStore:
    """Owner-scoped notes. Nothing is silently learned from a model response."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS notes (
                owner TEXT NOT NULL, name TEXT NOT NULL, text TEXT NOT NULL,
                sources TEXT NOT NULL, revision INTEGER NOT NULL, updated_at TEXT NOT NULL,
                PRIMARY KEY(owner, name))""")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _validate(owner: str, name: str | None = None) -> None:
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("Memory owner must be non-empty")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("Memory name must be non-empty")

    def put(self, owner: str, name: str, text: str, sources: dict[str, str] | None = None) -> MemoryNote:
        self._validate(owner, name)
        if not isinstance(text, str) or not text.strip() or len(text) > 12000:
            raise ValueError("Memory text must contain 1 to 12000 characters")
        sources = sources or {}
        if not isinstance(sources, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in sources.items()):
            raise ValueError("Memory sources must map document IDs to source versions")
        with self._connect() as db:
            db.execute(
                """INSERT INTO notes VALUES (?, ?, ?, ?, 1, ?)
                ON CONFLICT(owner, name) DO UPDATE SET text=excluded.text, sources=excluded.sources,
                revision=notes.revision+1, updated_at=excluded.updated_at""",
                (owner, name, text, json.dumps(sources, ensure_ascii=False), datetime.now(timezone.utc).isoformat()),
            )
        note = self.get(owner, name)
        if note is None:
            raise RuntimeError("Saved memory could not be read back")
        return note

    @staticmethod
    def _decode(row: sqlite3.Row) -> MemoryNote:
        return {
            "owner": row["owner"],
            "name": row["name"],
            "text": row["text"],
            "sources": json.loads(row["sources"]),
            "revision": row["revision"],
            "updated_at": row["updated_at"],
        }

    def get(self, owner: str, name: str) -> MemoryNote | None:
        self._validate(owner, name)
        with self._connect() as db:
            row = db.execute("SELECT * FROM notes WHERE owner=? AND name=?", (owner, name)).fetchone()
        return self._decode(row) if row else None

    def list(self, owner: str) -> builtins.list[MemoryNote]:
        self._validate(owner)
        with self._connect() as db:
            rows = db.execute("SELECT * FROM notes WHERE owner=? ORDER BY updated_at DESC, name", (owner,)).fetchall()
        return [self._decode(row) for row in rows]

    def delete(self, owner: str, name: str) -> bool:
        self._validate(owner, name)
        with self._connect() as db:
            return db.execute("DELETE FROM notes WHERE owner=? AND name=?", (owner, name)).rowcount == 1

    def preferences(self, owner: str, current_versions: dict[str, str] | None = None) -> tuple[builtins.list[MemoryNote], int]:
        """Only explicit preference/ notes; maximum three notes and 3000 characters."""
        self._validate(owner)
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM notes WHERE owner=? AND name LIKE 'preference/%' ORDER BY updated_at DESC, name LIMIT 100",
                (owner,),
            ).fetchall()
        result: builtins.list[MemoryNote] = []
        used, skipped = 0, 0
        for row in rows:
            note = self._decode(row)
            if current_versions is not None and any(current_versions.get(k) != v for k, v in note["sources"].items()):
                skipped += 1
                continue
            if len(result) >= 3 or used + len(note["text"]) > 3000:
                skipped += 1
                continue
            result.append(note)
            used += len(note["text"])
        return result, skipped

    def search(self, owner: str, query: str, limit: int = 3) -> builtins.list[MemoryNote]:
        """Bounded keyword recall; not an embedding-based memory search."""
        self._validate(owner)
        if not isinstance(query, str) or not query.strip() or type(limit) is not int or not 1 <= limit <= 5:
            raise ValueError("Memory query and limit are invalid")
        # A model may supply several Chinese/English keywords instead of one exact phrase.
        terms = list(dict.fromkeys([query.strip(), *re.findall(r"\w+", query)]))[:16]
        clauses, patterns = [], []
        for term in terms:
            escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            pattern = "%" + escaped + "%"
            clauses.append("(name LIKE ? ESCAPE '\\' OR text LIKE ? ESCAPE '\\')")
            patterns.extend([pattern, pattern])
        score = " + ".join(clauses)
        with self._connect() as db:
            rows = db.execute(
                f"SELECT *, ({score}) AS match_score FROM notes WHERE owner=? AND ({score}) > 0 "
                "ORDER BY match_score DESC, updated_at DESC, name LIMIT ?",
                [*patterns, owner, *patterns, limit],
            ).fetchall()
        return [self._decode(row) for row in rows]

    def recall(self, owner: str, names: builtins.list[str], current_versions: dict[str, str]) -> builtins.list[MemoryNote]:
        """Reject source-backed notes if their source changed or disappeared."""
        result = []
        for name in names:
            note = self.get(owner, name)
            if note is None:
                raise ValueError(f"Memory note does not exist: {name}")
            if any(current_versions.get(k) != v for k, v in note["sources"].items()):
                raise ValueError(f"Memory note references stale or unavailable sources: {name}")
            result.append(note)
        return result

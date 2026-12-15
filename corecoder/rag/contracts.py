"""Shared payload contracts; serialization remains ordinary JSON dictionaries."""

from __future__ import annotations

from typing import Any, Protocol, TypedDict


class SourceCatalog(Protocol):
    def list_documents(self) -> list[dict[str, Any]]: ...


class MemoryNote(TypedDict):
    owner: str
    name: str
    text: str
    sources: dict[str, str]
    revision: int
    updated_at: str


class ResearchResult(TypedDict):
    answer: str
    status: str
    citations: list[dict[str, Any]]
    invalid_citations: list[str]
    trace: list[dict[str, Any]]
    usage: dict[str, Any]
    stop_reason: str | None
    state: dict[str, Any]
    mode: str
    query_plan: dict[str, Any] | None
    runtime: dict[str, Any]
    limits: dict[str, int | float | None]

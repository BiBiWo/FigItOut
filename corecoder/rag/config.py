"""Explicit research configuration, with opt-in shell assignment import."""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import dotenv_values

if TYPE_CHECKING:
    from ..llm import LLM
    from .embeddings import APIEmbedding, LocalEmbedding, OfflineHashEmbedding
    from .reranking import CrossEncoderReranker


def configuration(shell_config: Path | None = None) -> dict[str, str]:
    """Read literal SJTU assignments without executing the user's shell file."""
    values = {}
    if shell_config is not None:
        for line in shell_config.expanduser().read_text(encoding="utf-8").splitlines():
            match = re.match(r"^\s*(?:export\s+)?(SJTU_(?:API_KEY|BASE_URL|MODEL\d*))\s*=\s*(.*)$", line)
            if not match:
                continue
            tokens = shlex.split(match[2], comments=True)
            if len(tokens) != 1 or "$" in tokens[0] or "`" in tokens[0]:
                raise ValueError(f"{match[1]} must be a literal value; export it in the environment instead")
            values[match[1]] = tokens[0]
    values.update({k: v for k, v in dotenv_values(Path.cwd() / ".env").items() if v is not None})
    values.update(os.environ)
    return values


@dataclass
class ResearchConfig:
    model: str
    api_key: str = field(repr=False)
    base_url: str | None = None
    timeout: float = 30
    max_output_tokens: int = 1024

    @classmethod
    def from_values(cls, values: Mapping[str, str], model: str | None = None) -> ResearchConfig:
        key = values.get("EVIDENCEDESK_API_KEY") or values.get("SJTU_API_KEY") or values.get("OPENAI_API_KEY")
        selected = model or values.get("EVIDENCEDESK_MODEL") or values.get("SJTU_MODEL") or values.get("CORECODER_MODEL")
        url = values.get("EVIDENCEDESK_BASE_URL") or values.get("SJTU_BASE_URL") or values.get("OPENAI_BASE_URL")
        if not key or not selected:
            raise ValueError("Configure a generation API key and model in .env/environment, or use --shell-config")
        return cls(selected, key, url)

    def make_llm(self) -> LLM:
        from ..llm import LLM

        llm = LLM(self.model, self.api_key, self.base_url, timeout=self.timeout, max_tokens=self.max_output_tokens)
        # Bound SDK-level retries; the upstream LLM already handles transient errors.
        llm.client = llm.client.with_options(max_retries=0)
        return llm

    def tool_factories(self, values: Mapping[str, str]) -> dict[str, Callable[[], LLM]]:
        from dataclasses import replace

        names = {
            "summarize_paper": values.get("EVIDENCEDESK_SUMMARY_MODEL") or values.get("SJTU_MODEL5") or self.model,
            "research_subquestion": values.get("EVIDENCEDESK_RESEARCH_MODEL") or self.model,
            "read_figure": values.get("EVIDENCEDESK_VISION_MODEL") or values.get("SJTU_MODEL5") or self.model,
        }
        return {tool: replace(self, model=model).make_llm for tool, model in names.items()}


def make_embedder(
    values: Mapping[str, str], backend: str = "local", model: str | None = None
) -> APIEmbedding | LocalEmbedding | OfflineHashEmbedding:
    from .embeddings import APIEmbedding, LocalEmbedding, OfflineHashEmbedding

    if backend == "offline":
        return OfflineHashEmbedding()
    if backend == "local":
        import torch

        threads = int(values.get("EVIDENCEDESK_CPU_THREADS", "4"))
        if not 1 <= threads <= 64:
            raise ValueError("EVIDENCEDESK_CPU_THREADS must be between 1 and 64")
        torch.set_num_threads(threads)
        return LocalEmbedding(
            model=model or values.get("EVIDENCEDESK_LOCAL_MODEL", "BAAI/bge-small-en-v1.5"),
            device="cpu",
            revision=values.get("EVIDENCEDESK_LOCAL_REVISION"),
        )
    key = values.get("EVIDENCEDESK_EMBEDDING_API_KEY")
    selected = model or values.get("EVIDENCEDESK_EMBEDDING_MODEL")
    if not key or not selected:
        raise ValueError("API embeddings require EVIDENCEDESK_EMBEDDING_API_KEY and EVIDENCEDESK_EMBEDDING_MODEL")
    return APIEmbedding(api_key=key, model=selected, base_url=values.get("EVIDENCEDESK_EMBEDDING_BASE_URL"))


def make_reranker(values: Mapping[str, str], index: Path | str | None = None) -> CrossEncoderReranker | None:
    """Explicit settings override the model/revision pair saved with an index."""
    model = values.get("EVIDENCEDESK_RERANKER")
    revision = values.get("EVIDENCEDESK_RERANKER_REVISION") or None
    if model is None and index is not None:
        index = Path(index)
        pointer = index / "CURRENT"
        if pointer.exists():
            generation = pointer.read_text().strip()
            if not re.fullmatch(r"[0-9a-f]{32}", generation):
                raise ValueError("Invalid index generation pointer")
            manifest = json.loads((index / "generations" / generation / "manifest.json").read_text())
            profile = manifest.get("retrieval_profile", {})
            model = profile.get("default_reranker")
            revision = revision or profile.get("default_reranker_revision")
    if not model or model.lower() in {"none", "off"}:
        return None
    from .reranking import CrossEncoderReranker

    return CrossEncoderReranker(model, revision)

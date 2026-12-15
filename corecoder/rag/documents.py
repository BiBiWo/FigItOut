"""Source-aware document loading and deterministic, lossless paragraph chunking."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Paragraph:
    paragraph_id: str
    section: str
    text: str
    page: int | None = None


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    source: str
    source_version: str
    paragraphs: list[Paragraph]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    paragraph_ids: list[str]
    source: str
    source_version: str
    order: int
    token_count: int
    page: int | None = None


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _clean(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Document text must be a string")
    return text.replace("\r\n", "\n").replace("\r", "\n").strip().lstrip("\ufeff")


def _document(doc_id: str, title: str, source: str, paragraphs: list[Paragraph]) -> Document:
    if not paragraphs:
        raise ValueError(f"No readable text in document {doc_id}")
    version = _hash({"title": title, "paragraphs": [asdict(p) for p in paragraphs]})
    return Document(doc_id, title, source, version, paragraphs)


def documents_from_qasper(data: dict) -> list[Document]:
    """Read title/abstract/full_text only; QA labels never enter the document."""
    if not isinstance(data, dict):
        raise TypeError("QASPER input must map paper IDs to paper objects")
    documents = []
    for doc_id, paper in sorted(data.items()):
        if not isinstance(paper, dict) or not isinstance(paper.get("full_text"), list):
            raise TypeError(f"Expected QASPER full_text for {doc_id}; evaluation files are not corpus inputs")
        title = _clean(paper.get("title", str(doc_id)))
        paragraphs = []
        abstract = _clean(paper.get("abstract") or "")
        if abstract:
            paragraphs.append(Paragraph("abstract", "Abstract", abstract))
        for section_idx, section in enumerate(paper["full_text"]):
            if not isinstance(section, dict) or not isinstance(section.get("paragraphs"), list):
                raise TypeError(f"Invalid section in {doc_id}")
            name = _clean(section.get("section_name") or "Untitled")
            page = section.get("page")
            if page is not None and (type(page) is not int or page < 1):
                raise ValueError(f"Invalid source page in {doc_id}")
            for paragraph_idx, raw in enumerate(section["paragraphs"]):
                text = _clean(raw)
                if text:
                    paragraphs.append(Paragraph(f"s{section_idx}:p{paragraph_idx}", name, text, page))
        source = paper.get("source_url", f"https://arxiv.org/abs/{doc_id}")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Invalid source location for {doc_id}")
        documents.append(_document(str(doc_id), title, source, paragraphs))
    return documents


def _load_markdown(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = []
    headings: list[tuple[int, str]] = []
    title, block, fence = path.stem, [], None

    def flush():
        text = _clean("\n".join(block))
        block.clear()
        if text:
            section = " / ".join(value for _, value in headings) or "Document"
            paragraphs.append(Paragraph(f"p{len(paragraphs)}", section, text))

    for line in raw.splitlines():
        fence_match = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if fence_match:
            mark = fence_match.group(1)
            if fence is None:
                fence = mark
            elif mark[0] == fence[0] and len(mark) >= len(fence):
                fence = None
            block.append(line)
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line) if fence is None else None
        if heading:
            flush()
            level, value = len(heading.group(1)), heading.group(2)
            if level == 1 and title == path.stem:
                title = value
            headings = [(n, h) for n, h in headings if n < level] + [(level, value)]
        elif not line.strip() and fence is None:
            flush()
        else:
            block.append(line)
    flush()
    source = str(path.resolve())
    return _document("md_" + _hash(source)[:20], title, source, paragraphs)


def _load_pdf(path: Path) -> Document:
    from pypdf import PdfReader

    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported")
    paragraphs = []
    for page_number, page in enumerate(reader.pages, 1):
        text = _clean(page.extract_text() or "")
        for paragraph_idx, value in enumerate(re.split(r"\n\s*\n", text)):
            value = _clean(value)
            if value:
                paragraphs.append(Paragraph(f"page{page_number}:p{paragraph_idx}", f"Page {page_number}", value, page_number))
    if not paragraphs:
        raise ValueError("PDF has no extractable text; scanned PDFs require OCR and are not supported")
    source = str(path.resolve())
    title = _clean(str(reader.metadata.title)) if reader.metadata and reader.metadata.title else path.stem
    return _document("pdf_" + _hash(source)[:20], title, source, paragraphs)


def load_documents(path: Path) -> list[Document]:
    """Load one file or a corpus-only directory. Unsupported inputs fail explicitly."""
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".markdown", ".pdf", ".json"})
        if not files:
            raise ValueError(f"No supported documents in {path}")
        result = [document for file in files for document in load_documents(file)]
        if len({doc.doc_id for doc in result}) != len(result):
            raise ValueError("Duplicate document IDs in corpus")
        return result
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return [_load_markdown(path)]
    if suffix == ".pdf":
        return [_load_pdf(path)]
    if suffix == ".json":
        return documents_from_qasper(json.loads(path.read_text(encoding="utf-8-sig")))
    raise ValueError(f"Unsupported document type: {suffix or '(none)'}")


@lru_cache(maxsize=1)
def _encoding():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text, disallowed_special=()))


def _split_long(text: str, limit: int) -> list[str]:
    """Split at Unicode boundaries; joining the fragments recovers every character."""
    encoding = _encoding()
    fragments = []
    while count_tokens(text) > limit:
        ids = encoding.encode(text, disallowed_special=())[:limit]
        while ids:
            try:
                prefix = b"".join(encoding.decode_single_token_bytes(token) for token in ids).decode("utf-8")
                break
            except UnicodeDecodeError:
                ids.pop()
        else:
            raise ValueError("Token limit cannot hold one Unicode character")
        # Prefer a nearby complete sentence, without losing whitespace or punctuation.
        boundaries = [m.end() for m in re.finditer(r"[.!?。！？](?:\s+|$)", prefix)]
        cut = next((n for n in reversed(boundaries) if n >= len(prefix) // 2), len(prefix))
        piece = prefix[:cut]
        # BPE tokenization can change at the new boundary; enforce the limit again.
        while count_tokens(piece) > limit:
            piece = piece[:-1]
        if not piece:
            raise ValueError("Token limit cannot hold a text fragment")
        fragments.append(piece)
        text = text[len(piece) :]
    if text:
        fragments.append(text)
    return fragments


def chunk_documents(documents: list[Document], max_tokens: int = 600) -> list[Chunk]:
    """Merge adjacent paragraphs within a section/page; never cross document boundaries."""
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 8:
        raise ValueError("max_tokens must be an integer >= 8")
    if len({doc.doc_id for doc in documents}) != len(documents):
        raise ValueError("Duplicate document IDs")
    return [chunk for doc in documents for chunk in _chunk_document(doc, max_tokens)]


def _chunk_document(doc: Document, max_tokens: int) -> list[Chunk]:
    chunks = []
    if len({p.paragraph_id for p in doc.paragraphs}) != len(doc.paragraphs):
        raise ValueError(f"Duplicate paragraph IDs in {doc.doc_id}")
    pending, ids = [], []
    section, page, order = None, None, 0

    def emit():
        nonlocal order
        if not pending:
            return
        text = "\n\n".join(pending)
        identity = [doc.doc_id, doc.source_version, "structure-v1", max_tokens, order, ids, text]
        chunks.append(
            Chunk(
                "c_" + _hash(identity)[:24],
                doc.doc_id,
                doc.title,
                section,
                text,
                ids.copy(),
                doc.source,
                doc.source_version,
                order,
                count_tokens(text),
                page,
            )
        )
        order += 1
        pending.clear()
        ids.clear()

    for paragraph in doc.paragraphs:
        if not paragraph.text:
            continue
        if paragraph.section != section or paragraph.page != page:
            emit()
            section, page = paragraph.section, paragraph.page
        parts = _split_long(paragraph.text, max_tokens)
        if len(parts) > 1:
            emit()
            for part in parts:
                pending.append(part)
                ids.append(paragraph.paragraph_id)
                emit()
            continue
        candidate = "\n\n".join([*pending, paragraph.text])
        if pending and count_tokens(candidate) > max_tokens:
            emit()
        pending.append(paragraph.text)
        ids.append(paragraph.paragraph_id)
    emit()
    return chunks

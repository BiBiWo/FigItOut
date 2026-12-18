"""Bind citations to the evidence, scope and visual observations of each answer."""

import hashlib
import json
import re

_CITATION = re.compile(r"\[\[([^\[\]\n]{1,256})\]\]")
_OBSERVATION_FIELDS = ("text", "vision_question", "vision_model", "uncertainties", "evidence_hash")
_ANSWER_MARKER = re.compile(
    r"^\s*(?:\#{1,6}\s+|[-+*]\s+)?(?:\*\*|__|`|\*)?"
    r"(INSUFFICIENT_EVIDENCE|CLARIFICATION_NEEDED)(?:\*\*|__|`|\*)?\s*[:：]"
)


def _evidence_hash(chunk: dict) -> str:
    fields = {
        key: chunk.get(key)
        for key in (
            "chunk_id",
            "doc_id",
            "source_version",
            "text",
            "paragraph_ids",
            "source",
            "section",
            "page",
        )
    }
    if chunk.get("kind") == "visual":
        from .visual import SOURCE_FIELDS

        fields.update({key: chunk.get(key) for key in (*SOURCE_FIELDS, "vision_question", "vision_model", "uncertainties")})
    return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def record_turn(answer, citations, ledger, doc_ids, page):
    """Freeze accepted IDs at answer time. Only observations vary for a given source."""
    sources = {}
    for citation in citations:
        cid = citation["chunk_id"]
        evidence = ledger[cid]
        sources[cid] = {key: evidence[key] for key in _OBSERVATION_FIELDS} if evidence.get("kind") == "visual" else None
    return {
        "answer_hash": hashlib.sha256(answer.encode()).hexdigest(),
        "doc_ids": list(doc_ids),
        "page": page,
        "sources": sources,
    }


def message_turns(messages, turns):
    """Match retained final answers from newest to oldest, even after prefix compaction."""
    turn = len(turns)
    result = {}
    for index in reversed(range(len(messages))):
        if not turn:
            break
        message = messages[index]
        if message["role"] != "assistant" or message.get("tool_calls"):
            continue
        digest = hashlib.sha256((message.get("content") or "").encode()).hexdigest()
        if digest == turns[turn - 1]["answer_hash"]:
            result[index] = turn
            turn -= 1
    return result


def turn_evidence(record, ledger):
    # The ledger has already been checked against the current documents and PDF.
    # Reuse its source fields and verify each older observation against the same image.
    evidence = {}
    for cid, observation in record["sources"].items():
        source = ledger.get(cid)
        if source is None:
            raise ValueError("unknown citation source")
        if source.get("kind") == "visual":
            if not isinstance(observation, dict) or set(observation) != set(_OBSERVATION_FIELDS):
                raise ValueError("invalid saved observation")
            source = {**source, **observation}
            if _evidence_hash(source) != source["evidence_hash"]:
                raise ValueError("saved observation changed")
        elif observation is not None:
            raise ValueError("unexpected observation for text")
        evidence[cid] = source
    return evidence


def check_citations(answer, ledger, doc_ids, visual_page, *, workspace_success=False):
    ids = list(dict.fromkeys(_CITATION.findall(answer)))
    invalid = [
        cid
        for cid in ids
        if cid not in ledger
        or (doc_ids and ledger[cid]["doc_id"] not in doc_ids)
        or (visual_page is not None and ledger[cid].get("kind") == "visual" and ledger[cid].get("page") != visual_page)
    ]
    citations = [
        {
            k: evidence.get(k)
            for k in (
                "chunk_id",
                "doc_id",
                "title",
                "section",
                "paragraph_ids",
                "source",
                "source_version",
                "page",
                "text",
            )
        }
        for cid in ids
        if cid not in invalid
        for evidence in [ledger[cid]]
    ]
    for citation in citations:
        evidence = ledger[citation["chunk_id"]]
        if evidence.get("kind") == "visual":
            citation.update(
                {
                    key: evidence.get(key)
                    for key in (
                        "kind",
                        "bbox",
                        "pdf_sha256",
                        "image_sha256",
                        "element_type",
                        "coordinate_system",
                        "vision_model",
                        "vision_question",
                        "uncertainties",
                        "observation_verified",
                        "source_label",
                    )
                }
            )
    if invalid or "[[" in _CITATION.sub("", answer):
        return "invalid_citations", citations, invalid
    markers = set()
    fence = None
    for line in answer.splitlines():
        delimiter = re.match(r"^\s*(`{3,}|~{3,})", line)
        if delimiter:
            token = delimiter[1]
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            continue
        if fence is None and (marker := _ANSWER_MARKER.match(line)):
            markers.add(marker[1])
    if "INSUFFICIENT_EVIDENCE" in markers:
        return "insufficient_evidence", citations, []
    if "CLARIFICATION_NEEDED" in markers:
        return "needs_clarification", citations, []
    if answer.startswith("OPERATION_COMPLETE:") and workspace_success:
        return "operation_complete", citations, []
    return ("ok" if citations else "missing_citations"), citations, []


def load_turns(data):
    turns = data.get("citation_turns", [])
    if not isinstance(turns, list):
        raise ValueError("invalid citation history")  # noqa: TRY004 - malformed persisted schema
    for record in turns:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("answer_hash"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", record["answer_hash"])
            or not isinstance(record.get("doc_ids"), list)
            or not all(isinstance(doc, str) for doc in record["doc_ids"])
            or not isinstance(record.get("sources"), dict)
            or "page" not in record
            or (record["page"] is not None and type(record["page"]) is not int)
        ):
            raise ValueError("invalid citation turn")
    return turns

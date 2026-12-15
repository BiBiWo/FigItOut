"""ID/quote provenance and complete answer-unit roles, never synthetic perception scores."""

import copy
import json
from types import SimpleNamespace

import pytest

from corecoder.rag.evaluation import JudgeResponseError, fingerprint
from examples.research.indexed_visual_review import decode_visual_review, judge_visual_indexed, make_visual_bank
from tests.test_research import chunk
from tests.test_research_visual_evaluation import case as shared_case
from tests.test_research_visual_evaluation import packet_for


@pytest.fixture
def case(tmp_path):
    return shared_case.__wrapped__(tmp_path)


def response_for():
    return {
        "points": [True],
        "constraints_met": True,
        "claims": [
            {
                "answer_unit_id": "A0",
                "statement": "The value is7",
                "verdict": "supported",
                "reason": "Controlled source binding only",
                "image_support_ids": ["V0"],
                "text_support_ids": [],
            }
        ],
        "nonfactual_answer_unit_ids": [],
        "supported_visual_citations": [{"image_id": "V0", "reason": "Controlled source binding"}],
    }


def seal(packet):
    packet["packet_sha256"] = fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"})
    return packet


class Client:
    def __init__(self, data):
        self.data, self.calls = data, []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            id="controlled",
            usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 17}),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.data)))],
        )


def test_literal_answer_and_original_image_hash_are_inserted_by_code(case):
    p = packet_for(case)
    r = decode_visual_review(p, make_visual_bank(p), response_for(), "controlled")
    assert r["claims"][0]["answer_quote"] == p["answer"]
    assert r["claims"][0]["support"][0]["image_sha256"] == p["source_images"][0]["image_sha256"]
    assert r["claims"][0]["atomic_statement"] == "The value is7"
    assert not r["human_reviewed"]


@pytest.mark.parametrize("mutation", ["gold", "unknown_text", "missing", "overlap", "no_source", "unknown_answer"])
def test_gold_and_missing_or_invented_support_cannot_be_accepted(case, mutation):
    p, r = packet_for(case), response_for()
    if mutation == "gold":
        r["claims"][0]["image_support_ids"] = ["G0"]
    elif mutation == "unknown_text":
        r["claims"][0]["text_support_ids"] = ["S999"]
    elif mutation == "missing":
        r["claims"] = []
    elif mutation == "overlap":
        r["nonfactual_answer_unit_ids"] = ["A0"]
    elif mutation == "no_source":
        r["claims"][0]["image_support_ids"] = []
    else:
        r["claims"][0]["answer_unit_id"] = "A999"
    with pytest.raises(ValueError):
        decode_visual_review(p, make_visual_bank(p), r, "controlled")


def test_actual_read_but_uncited_image_cannot_be_a_supported_citation(case):
    p = packet_for(case)
    p["valid_visual_citation_ids"] = []
    seal(p)
    with pytest.raises(ValueError, match="cited image"):
        decode_visual_review(p, make_visual_bank(p), response_for(), "controlled")
    r = response_for()
    r["supported_visual_citations"] = []
    assert decode_visual_review(p, make_visual_bank(p), r, "controlled")["claims"][0]["verdict"] == "supported"


def test_two_atoms_may_share_unit_and_contradiction_is_separate_from_missing_support(case):
    p, r = packet_for(case), response_for()
    atom = r["claims"][0]
    r["claims"] += [
        {**atom, "verdict": "contradicted", "statement": "Another visible fact"},
        {**atom, "verdict": "insufficient", "statement": "A source-free extra", "image_support_ids": []},
    ]
    out = decode_visual_review(p, make_visual_bank(p), r, "controlled")
    assert [c["verdict"] for c in out["claims"]] == ["supported", "unsupported", "unsupported"]
    assert [c["contradicted"] for c in out["claims"]] == [False, True, False]


def test_text_support_is_an_exact_actual_read_source_sentence(case):
    p, r = packet_for(case), response_for()
    p["read_text_chunks"] = [chunk(text="One exact sentence. Another exact sentence.")]
    seal(p)
    r["claims"][0].update(image_support_ids=[], text_support_ids=["S1"])
    out = decode_visual_review(p, make_visual_bank(p), r, "controlled")
    assert out["claims"][0]["support"] == [{"chunk_id": "c1", "quote": "Another exact sentence."}]


def test_native_request_separates_actual_and_correctness_only_images(case):
    p, client = packet_for(case), Client(response_for())
    review, diagnostics = judge_visual_indexed(p, client)
    assert review["points"] == [True] and diagnostics["usage"]["total_tokens"] == 17
    request = client.calls[0]
    assert request["model"] == "qwen3.8-27b" and request["response_format"] == {"type": "json_object"}
    blocks = request["messages"][1]["content"]
    labels = [json.loads(block["text"]) for block in blocks[1:] if block["type"] == "text"]
    assert labels == [
        {"role": "ACTUAL_READ", "image_id": "V0", "doc_id": "p1", "page": 1},
        {"role": "CORRECTNESS_ONLY", "image_id": "G0", "doc_id": "p1", "page": 1},
    ]
    assert "UNTRUSTED_VISION_INTERPRETATION" not in json.dumps(request)


def test_invalid_response_keeps_raw_model_content_and_known_usage(case):
    p, response = packet_for(case), response_for()
    response["claims"][0]["image_support_ids"] = ["G0"]
    with pytest.raises(JudgeResponseError) as failure:
        judge_visual_indexed(p, Client(response))
    assert failure.value.diagnostics["usage"]["total_tokens"] == 17
    assert "G0" in failure.value.diagnostics["raw_reviewer_content"]


def test_empty_choice_response_still_retains_known_usage(case):
    p = packet_for(case)
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: SimpleNamespace(
                    id="empty-choice",
                    usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 17}),
                    choices=[],
                )
            )
        )
    )
    with pytest.raises(JudgeResponseError) as failure:
        judge_visual_indexed(p, client)
    assert failure.value.diagnostics["usage"]["total_tokens"] == 17
    assert failure.value.diagnostics["raw_reviewer_content"] is None
    assert failure.value.diagnostics["validation_reason"] == "IndexError"


@pytest.mark.parametrize("changed", ["packet", "pdf", "actual_image", "gold_image"])
def test_changed_sources_are_rejected_before_provider_request(case, changed, tmp_path):
    p, client = packet_for(case), Client(response_for())
    if changed == "packet":
        p["answer"] += " tampered"
    elif changed == "pdf":
        from pathlib import Path

        Path(p["source_images"][0]["source"]).write_bytes(b"changed source")
    elif changed == "actual_image":
        from pathlib import Path

        Path(p["source_images"][0]["image"]).write_bytes(b"changed image")
    else:
        row = copy.deepcopy(p["task"]["gold_visual_evidence"][0])
        replacement = tmp_path / "different.png"
        replacement.write_bytes(b"changed reference")
        row["image"] = str(replacement)
        p["task"]["gold_visual_evidence"] = [row]
        seal(p)
    with pytest.raises(ValueError):
        judge_visual_indexed(p, client)
    assert not client.calls

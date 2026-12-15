"""Indexed judging must preserve literal spans and reject missing or invented evidence."""

import copy
import json
from types import SimpleNamespace

import pytest

from corecoder.rag.evaluation import JudgeResponseError, review_packet
from examples.research.indexed_answer_review import decode_review, judge_indexed, make_bank
from tests.test_research import chunk


def fixture():
    source = chunk(text="One supported fact. A second source sentence.")
    task = {
        "task_id": "indexed",
        "task_type": "single_paper",
        "question": "What fact?",
        "turns": [{"role": "user", "content": "What fact?"}],
        "doc_ids": ["p1"],
        "expected_points": ["One supported fact"],
        "unanswerable": False,
        "gold_evidence": [{"doc_id": "p1", "paragraph_id": "para-0", "text": source["text"]}],
    }
    prediction = {
        "arm": "single_agent",
        "result": {
            "answer": "**One supported fact** [[c1]].\nA source-free extra.\n# Heading",
            "status": "ok",
            "trace": [{"event": "tool_end", "tool": "read_section", "result_ids": ["c1"]}],
            "citations": [source],
        },
    }
    packet = review_packet(task, prediction, {"c1": source})
    response = {
        "points": [True],
        "constraints_met": True,
        "refusal_correct": False,
        "claims": [
            {
                "answer_unit_id": "A0",
                "statement": "One supported fact",
                "verdict": "supported",
                "reason": "Source states it",
                "support_ids": ["S0"],
            },
            {
                "answer_unit_id": "A1",
                "statement": "The source-free extra",
                "verdict": "insufficient",
                "reason": "Not in read source",
                "support_ids": [],
            },
        ],
        "nonfactual_answer_unit_ids": ["A2"],
        "supported_citations": [{"chunk_id": "c1", "reason": "Supports the first statement"}],
        "gold_evidence_support": [
            {"candidate_id": "G0", "answer_unit_id": "A0", "reason": "Correct source information used and cited"}
        ],
    }
    return packet, response


def test_index_selection_preserves_markdown_quotes_and_original_gold_source():
    packet, response = fixture()
    bank = make_bank(packet)
    review = decode_review(packet, bank, response, "controlled-judge")
    assert review["claims"][0]["answer_quote"] == "**One supported fact** [[c1]]."
    assert review["claims"][0]["support"] == [{"chunk_id": "c1", "quote": "One supported fact."}]
    assert review["claims"][1]["verdict"] == "unsupported" and not review["claims"][1]["contradicted"]
    assert review["gold_evidence_support"][0]["evidence_quote"] == "One supported fact."
    assert review["human_reviewed"] is False


def test_judge_cannot_omit_answer_units_or_invent_source_and_gold_ids():
    packet, good = fixture()
    bank = make_bank(packet)
    bad = copy.deepcopy(good)
    bad["claims"].pop()
    with pytest.raises(ValueError, match="Every answer unit"):
        decode_review(packet, bank, bad, "controlled-judge")
    bad = copy.deepcopy(good)
    bad["claims"][0]["support_ids"] = ["S999"]
    with pytest.raises(ValueError, match="source unit"):
        decode_review(packet, bank, bad, "controlled-judge")
    bad = copy.deepcopy(good)
    bad["gold_evidence_support"][0]["candidate_id"] = "G999"
    with pytest.raises(ValueError, match="Unknown gold"):
        decode_review(packet, bank, bad, "controlled-judge")
    packet["answer"] += " changed after export"
    with pytest.raises(ValueError, match="packet changed"):
        make_bank(packet)


def test_invalid_model_response_keeps_raw_content_and_known_usage():
    packet, response = fixture()
    response["claims"][0]["support_ids"] = ["S999"]
    raw = json.dumps(response)

    class Client:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(
                id="controlled-response",
                usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 17}),
                choices=[SimpleNamespace(message=SimpleNamespace(content=raw))],
            )

    client = Client()
    with pytest.raises(JudgeResponseError) as failure:
        judge_indexed(packet, client)
    assert client.calls == 1
    assert failure.value.diagnostics["raw_reviewer_content"] == raw
    assert failure.value.diagnostics["usage"]["total_tokens"] == 17

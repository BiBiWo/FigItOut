import hashlib
import json
from types import SimpleNamespace

import pytest

from corecoder.rag.evaluation import JudgeResponseError, fingerprint
from examples.research.review_unified_testset import empty_visual_review, process_review, visual_review


def visual_packet():
    return {
        "task_id": "visual",
        "task": {"expected_points": ["a value"], "gold_visual_evidence": []},
        "packet_sha256": "packet",
        "answer": "",
        "source_images": [],
        "read_text_chunks": [],
        "valid_visual_citation_ids": [],
    }


def test_empty_visual_rule_cannot_mark_a_nonempty_answer_successful():
    packet = visual_packet()
    review = empty_visual_review(packet)
    assert review["points"] == [False] and review["reviewer_type"] == "rule"
    packet["answer"] = "An answer"
    with pytest.raises(ValueError, match="Empty-answer rule"):
        empty_visual_review(packet)


def test_gold_image_cannot_be_presented_as_actually_read_support(tmp_path):
    image = tmp_path / "gold.png"
    image.write_bytes(b"controlled fake image payload")
    checksum = hashlib.sha256(image.read_bytes()).hexdigest()
    packet = visual_packet()
    packet.update(
        answer="Value is 12.",
        task={
            "expected_points": ["12"],
            "gold_visual_evidence": [{"doc_id": "paper", "page": 1, "image": str(image), "image_sha256": checksum}],
        },
    )
    data = {
        "points": [True],
        "constraints_met": True,
        "claims": [
            {
                "answer_quote": "12",
                "verdict": "supported",
                "reason": "gold image",
                "support": [{"visual_id": "gold-not-read", "image_sha256": checksum, "reason": "gold"}],
            }
        ],
        "supported_visual_citations": [],
    }

    class Client:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return SimpleNamespace(
                id="controlled-response", usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)))]
            )

    with pytest.raises(JudgeResponseError):
        visual_review(packet, Client())


def test_review_resume_preserves_unknown_inflight_attempt(tmp_path):
    task = {"task_id": "case", "requires_visual": False}
    path = tmp_path / (fingerprint("case")[:24] + ".json")
    path.write_text(json.dumps({"task_id": "case", "status": "started"}))
    process_review(task, {}, None, None, None, tmp_path)
    result = json.loads(path.read_text())
    assert result["status"] == "interrupted" and result["usage_unknown"]

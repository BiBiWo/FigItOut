"""Recovery records actual SDK attempts and never repeats an interrupted call."""

import json
from types import SimpleNamespace

from corecoder.rag.evaluation import fingerprint, write_json
from examples.research.recover_indexed_reviews import recover_one
from tests.test_indexed_answer_review import fixture
from tests.test_research import chunk


def source_record():
    packet, response = fixture()
    source = chunk(text="One supported fact. A second source sentence.")
    record = {
        "arm": "single_agent",
        "complete": True,
        "packet": packet,
        "result": {
            "answer": packet["answer"],
            "status": "ok",
            "trace": [{"event": "tool_end", "tool": "read_section", "result_ids": ["c1"]}],
            "citations": [source],
        },
    }
    return packet["task"], record, {"status": "failed", "error_type": "RateLimitError"}, {"c1": source}, response


class Client:
    def __init__(self, response):
        self.response, self.calls = response, 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            id="controlled",
            usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 31}),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.response)))],
        )


def test_recovery_saves_raw_response_and_does_not_repeat_validated_attempt(tmp_path):
    task, record, parent, chunks, response = source_record()
    client = Client(response)
    result = recover_one(task, record, parent, chunks, client, tmp_path)
    assert result["status"] == "ok" and result["provider_attempts"] == 1
    assert result["usage"]["total_tokens"] == 31 and result["usage_unknown"] is False
    assert json.loads(result["diagnostics"]["raw_reviewer_content"]) == response
    assert recover_one(task, record, parent, chunks, client, tmp_path) == result
    assert client.calls == 1


def test_recovery_keeps_invalid_review_usage_and_interrupted_attempt(tmp_path):
    task, record, parent, chunks, response = source_record()
    response["claims"][0]["support_ids"] = ["S999"]
    client = Client(response)
    result = recover_one(task, record, parent, chunks, client, tmp_path)
    assert result["status"] == "failed" and result["provider_attempts"] == 1
    assert result["usage"]["total_tokens"] == 31 and result["usage_unknown"] is False
    assert result["diagnostics"]["raw_reviewer_content"]
    path = tmp_path / (fingerprint(task["task_id"])[:24] + ".json")
    result.update(status="started", usage=None)
    write_json(path, result)
    recovered = recover_one(task, record, parent, chunks, client, tmp_path)
    assert recovered["status"] == "interrupted" and recovered["usage_unknown"]
    assert client.calls == 1

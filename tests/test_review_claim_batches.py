"""Batch judging preserves source bindings, unknowns and resumable request accounting."""

import copy
import json
from types import SimpleNamespace

import httpx
import pytest
from openai import RateLimitError

from corecoder.rag.evaluation import fingerprint
from examples.research.indexed_answer_review import make_bank
from examples.research.review_claim_batches import decode_batch, main, review_packet_batches
from tests.test_indexed_answer_review import fixture


class Client:
    def __init__(self, fail_at=None, invalid_at=None):
        self.chat = SimpleNamespace(completions=self)
        self.calls = []
        self.fail_at, self.invalid_at = fail_at, invalid_at

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == self.fail_at:
            raise RateLimitError(
                "controlled cooldown",
                response=httpx.Response(
                    429, headers={"retry-after": "60"}, request=httpx.Request("POST", "https://test.invalid")
                ),
                body=None,
            )
        payload = json.loads(kwargs["messages"][1]["content"])
        claims, nonfactual = [], []
        for aid in payload["answer_units"]:
            if aid == "A2":
                nonfactual.append(aid)
            else:
                claims.append(
                    {
                        "answer_unit_id": aid,
                        "statement": "An atomic fact",
                        "reason": "Controlled source check",
                        "verdict": "supported" if aid == "A0" else "insufficient",
                        "support_ids": ["S0"] if aid == "A0" else [],
                    }
                )
        if len(self.calls) == self.invalid_at:
            claims[0]["support_ids"] = ["S999"]
        return SimpleNamespace(
            usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 17}),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "claims": claims,
                                "nonfactual_answer_unit_ids": nonfactual,
                            }
                        )
                    )
                )
            ],
        )


def test_complete_review_retains_atomic_quotes_without_task_grades_or_reference_leak(tmp_path):
    packet, _ = fixture()
    original = copy.deepcopy(packet)
    client = Client()
    result = review_packet_batches(packet, client, tmp_path, batch_size=1)
    assert packet == original
    assert len(client.calls) == 3
    assert result["overall_metrics"]["faithfulness"] == 0.5
    assert result["overall_metrics"]["unsupported_claim_rate"] == 0.5
    assert result["fully_validated"] and not result["unreviewed_answer_unit_ids"]
    assert result["claims"][0]["answer_quote"] == "**One supported fact** [[c1]]."
    assert result["claims"][0]["support"] == [{"chunk_id": "c1", "quote": "One supported fact."}]
    assert result["claims"][0]["atomic_statement"] == "An atomic fact"
    for call in client.calls:
        payload = json.loads(call["messages"][1]["content"])
        assert set(payload) == {"question", "answer_status", "answer_units", "source_units", "source_metadata"}
    assert not {"points", "constraints_met", "refusal_correct"} & result.keys()
    assert result["provider_attempts"] == 3 and result["usage_unknown"] == 0
    assert review_packet_batches(packet, client, tmp_path, batch_size=1) == result
    assert len(client.calls) == 3


@pytest.mark.parametrize("mutation", ["missing", "unread", "cross_batch", "no_source", "overlap"])
def test_batch_cannot_omit_units_or_invent_source_binding(mutation):
    packet, response = fixture()
    bank = make_bank(packet)
    response = {"claims": response["claims"][:1], "nonfactual_answer_unit_ids": []}
    if mutation == "missing":
        response["claims"] = []
    elif mutation == "unread":
        response["claims"][0]["support_ids"] = ["S999"]
    elif mutation == "cross_batch":
        response["claims"][0]["answer_unit_id"] = "A1"
    elif mutation == "no_source":
        response["claims"][0]["support_ids"] = []
    else:
        response["nonfactual_answer_unit_ids"] = ["A0"]
    with pytest.raises(ValueError):
        decode_batch(packet, bank, ["A0"], response, "controlled")


def test_multiple_atoms_from_same_answer_unit_are_preserved():
    packet, response = fixture()
    atom = response["claims"][0]
    result = decode_batch(
        packet,
        make_bank(packet),
        ["A0"],
        {
            "claims": [atom, {**atom, "statement": "Another atomic fact"}],
            "nonfactual_answer_unit_ids": [],
        },
        "controlled",
    )
    assert len(result["claims"]) == 2
    assert result["claims"][1]["atomic_statement"] == "Another atomic fact"


def test_invalid_batch_keeps_raw_usage_and_leaves_whole_answer_metric_unknown(tmp_path):
    packet, _ = fixture()
    client = Client(invalid_at=2)
    result = review_packet_batches(packet, client, tmp_path, batch_size=1)
    assert result["overall_metrics"] is None
    assert result["validated_batches_only_metrics"]["faithfulness"] == 1
    assert result["unreviewed_answer_unit_ids"] == ["A1"]
    failed = json.loads((tmp_path / "batch-001.json").read_text())
    assert failed["status"] == "failed" and failed["usage"]["total_tokens"] == 17
    assert "S999" in failed["raw_reviewer_content"]
    assert not failed["usage_unknown"]


def test_cooldown_survives_resume_and_failed_request_is_not_repeated(tmp_path, monkeypatch):
    packet, _ = fixture()
    client = Client(fail_at=1)
    first = review_packet_batches(packet, client, tmp_path, batch_size=1)
    assert first["saved_batches"] == 1 and first["usage_unknown"] == 1
    assert first["overall_metrics"] is None
    review_packet_batches(packet, client, tmp_path, batch_size=1)
    assert len(client.calls) == 1
    monkeypatch.setattr("examples.research.review_claim_batches.time.time", lambda: first["retry_at_unix"] + 1)
    final = review_packet_batches(packet, client, tmp_path, batch_size=1)
    assert len(client.calls) == 3
    assert final["provider_attempts"] == 3 and final["overall_metrics"] is None
    assert final["unreviewed_answer_unit_ids"] == ["A0"]


def test_interrupted_reserved_request_is_retained_as_unknown(tmp_path):
    packet, _ = fixture()
    client = Client()
    review_packet_batches(packet, client, tmp_path)
    path = tmp_path / "batch-000.json"
    row = json.loads(path.read_text())
    row.update(status="started", usage=None)
    path.write_text(json.dumps(row))
    result = review_packet_batches(packet, client, tmp_path)
    assert len(client.calls) == 1
    assert json.loads(path.read_text())["status"] == "interrupted"
    assert result["usage_unknown"] == 1 and result["overall_metrics"] is None


def test_changed_config_or_sealed_packet_refused_before_calls(tmp_path):
    packet, _ = fixture()
    client = Client()
    review_packet_batches(packet, client, tmp_path)
    with pytest.raises(ValueError, match="configuration changed"):
        review_packet_batches(packet, client, tmp_path, model="different")
    packet["answer"] += " tampered"
    with pytest.raises(ValueError, match="packet changed"):
        review_packet_batches(packet, client, tmp_path)
    assert len(client.calls) == 1


def test_empty_answer_is_not_reported_as_perfect_faithfulness(tmp_path):
    packet, _ = fixture()
    packet["answer"] = ""
    packet["packet_sha256"] = fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"})
    client = Client()
    result = review_packet_batches(packet, client, tmp_path)
    assert not client.calls and result["overall_metrics"] is None and result["claim_count"] == 0


def test_input_limit_keeps_all_units_unreviewed_without_api_call(tmp_path, monkeypatch):
    packet, _ = fixture()
    monkeypatch.setattr(
        "examples.research.review_claim_batches._encoding", lambda: SimpleNamespace(encode=lambda *a, **k: range(24001))
    )
    client = Client()
    result = review_packet_batches(packet, client, tmp_path)
    assert not client.calls and result["provider_attempts"] == 0
    assert result["unreviewed_answer_unit_ids"] == ["A0", "A1", "A2"]
    assert result["overall_metrics"] is None


def test_cli_rejects_unapproved_endpoint_before_constructing_client(tmp_path, monkeypatch):
    packet, _ = fixture()
    source = tmp_path / "prediction.json"
    source.write_text(json.dumps({"packet": packet}))
    monkeypatch.setattr(
        "examples.research.review_claim_batches.configuration", lambda _: {"SJTU_BASE_URL": "https://other.invalid"}
    )
    monkeypatch.setattr("examples.research.review_claim_batches.OpenAI", lambda **_: pytest.fail("Unapproved client constructed"))
    with pytest.raises(ValueError, match="authorized SJTU"):
        main([str(source), str(tmp_path / "reviews")])
    assert not (tmp_path / "reviews").exists()


def test_cli_reviews_prediction_packet_with_retry_free_client(tmp_path, monkeypatch, capsys):
    packet, _ = fixture()
    source = tmp_path / "prediction.json"
    source.write_text(json.dumps({"packet": packet}))
    monkeypatch.setattr(
        "examples.research.review_claim_batches.configuration",
        lambda _: {
            "SJTU_BASE_URL": "https://models.sjtu.edu.cn/api/v1",
            "SJTU_API_KEY": "fake-no-network",
        },
    )

    class ContextClient(Client):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    client = ContextClient()

    def factory(**kwargs):
        assert kwargs["max_retries"] == 0 and kwargs["timeout"] == 60
        return client

    monkeypatch.setattr("examples.research.review_claim_batches.OpenAI", factory)
    main([str(source), str(tmp_path / "reviews"), "--batch-size", "1"])
    status = json.loads(capsys.readouterr().out)
    assert status["fully_validated"] and status["provider_attempts"] == 3
    assert len(client.calls) == 3

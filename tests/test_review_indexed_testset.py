"""Complete-run gates and exactly-accounted, non-overwriting indexed review jobs."""

import hashlib
import json

import pytest

from corecoder.rag.evaluation import fingerprint, write_json
from examples.research import review_indexed_testset as module
from tests.test_indexed_answer_review import fixture
from tests.test_indexed_visual_review import Client, response_for
from tests.test_research_visual_evaluation import case as shared_case
from tests.test_research_visual_evaluation import packet_for


def text_case():
    packet, response = fixture()
    packet["task"]["requires_visual"] = False
    packet["packet_sha256"] = fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"})
    record = {
        "task_id": packet["task_id"],
        "arm": packet["arm"],
        "complete": True,
        "packet": packet,
        "result": {"answer": packet["answer"], "status": packet["status"]},
    }
    return packet["task"], record, response


def test_text_model_journal_and_replay_preserve_known_usage(tmp_path):
    task, record, response = text_case()
    client = Client(response)
    row = module.process_one(task, record, None, None, client, tmp_path)
    assert row["status"] == "ok" and row["provider_attempts"] == 1 and not row["usage_unknown"]
    assert row["prediction_sha256"] == fingerprint(record) and row["usage"]["total_tokens"] == 17
    assert module.process_one(task, record, None, None, client, tmp_path) == row
    assert len(client.calls) == 1 and client.calls[0]["model"] == "deepseek-chat"


def test_visual_uses_original_indexed_images_and_fixed_model(tmp_path):
    case = shared_case.__wrapped__(tmp_path)
    packet = packet_for(case)
    task = packet["task"]
    record = {
        "task_id": task["task_id"],
        "complete": True,
        "packet": packet,
        "result": {"answer": packet["answer"], "status": packet["status"]},
    }
    client = Client(response_for())
    row = module.process_one(task, record, None, None, client, tmp_path / "reviews")
    assert row["status"] == "ok" and row["review"]["review_method"] == "image-and-text-indexed-atomic-v1"
    assert client.calls[0]["model"] == "qwen3.8-27b"


def test_empty_answer_rule_makes_no_api_request(tmp_path):
    task, record, _ = text_case()
    packet = record["packet"]
    packet["answer"] = record["result"]["answer"] = ""
    packet["valid_citation_ids"] = []
    packet["packet_sha256"] = fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"})
    client = Client(None)
    row = module.process_one(task, record, None, None, client, tmp_path)
    assert row["status"] == "ok" and row["review"]["reviewer_type"] == "rule"
    assert row["provider_attempts"] == 0 and not row["usage_unknown"] and not client.calls


def test_failed_response_and_interrupted_attempt_are_never_repeated(tmp_path):
    task, record, response = text_case()
    response["claims"][0]["support_ids"] = ["S999"]
    client = Client(response)
    row = module.process_one(task, record, None, None, client, tmp_path)
    assert row["status"] == "failed" and row["provider_attempts"] == 1 and not row["usage_unknown"]
    assert "S999" in row["diagnostics"]["raw_reviewer_content"]
    module.process_one(task, record, None, None, client, tmp_path)
    assert len(client.calls) == 1
    path = tmp_path / (fingerprint(task["task_id"])[:24] + ".json")
    row.update(status="started", usage=None)
    write_json(path, row)
    resumed = module.process_one(task, record, None, None, client, tmp_path)
    assert resumed["status"] == "interrupted" and resumed["usage_unknown"] and len(client.calls) == 1


@pytest.mark.parametrize("change", ["record_id", "packet_id", "answer", "status", "arm", "incomplete"])
def test_mismatched_inputs_refused_before_provider_request(tmp_path, change):
    task, record, response = text_case()
    if change == "record_id":
        record["task_id"] = "other"
    elif change == "packet_id":
        record["packet"]["task_id"] = "other"
    elif change == "answer":
        record["result"]["answer"] = "different"
    elif change == "status":
        record["result"]["status"] = "error"
    elif change == "arm":
        record["arm"] = "other"
    else:
        record["complete"] = False
    if change == "packet_id":
        p = record["packet"]
        p["packet_sha256"] = fingerprint({k: v for k, v in p.items() if k != "packet_sha256"})
    client = Client(response)
    with pytest.raises(ValueError):
        module.process_one(task, record, None, None, client, tmp_path)
    assert not client.calls


def test_saved_review_cannot_be_reused_for_a_changed_prediction(tmp_path):
    task, record, response = text_case()
    client = Client(response)
    module.process_one(task, record, None, None, client, tmp_path)
    record["added_after_review"] = True
    with pytest.raises(ValueError, match="different inputs"):
        module.process_one(task, record, None, None, client, tmp_path)
    assert len(client.calls) == 1


def fixture_run(tmp_path):
    dataset, run, root = [tmp_path / name for name in ("dataset", "run", "index")]
    for directory in (dataset, run, root / "generations/g", root / "visuals"):
        directory.mkdir(parents=True, exist_ok=True)
    tasks = [{"task_id": str(i), "split": "test"} for i in range(200)]
    source = dataset / "test.jsonl"
    source.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    task_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(dataset / "manifest.json", {"tasks_sha256": task_sha, "unique_scenarios": 240})
    manifest = {}
    for filename, key in (("chunks.sqlite3", "metadata_sha256"), ("vectors.faiss", "index_sha256")):
        path = root / "generations/g" / filename
        path.write_bytes(b"Controlled fingerprint fixture, not a real database/index")
        manifest[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(root / "generations/g/manifest.json", manifest)
    (root / "CURRENT").write_text("g\n")
    (root / "visuals/catalog.json").write_text("{}")
    write_json(
        run / "config.json",
        {
            "arm": "single_agent",
            "files_sha256": {str(source): task_sha},
            "index": str(root),
            "index_generation": "g",
            "index_manifest": manifest,
            "visual_catalog_sha256": hashlib.sha256((root / "visuals/catalog.json").read_bytes()).hexdigest(),
        },
    )
    for task in tasks:
        write_json(run / (fingerprint(task["task_id"])[:24] + ".json"), {"task_id": task["task_id"], "complete": True})
    return dataset, run, root


def test_plan_only_validates_all200_without_credentials_or_model_client(tmp_path, monkeypatch, capsys):
    dataset, run, _ = fixture_run(tmp_path)
    monkeypatch.setattr(module, "configuration", lambda *_: pytest.fail("Plan must not read credentials"))
    monkeypatch.setattr(module, "OpenAI", lambda **_: pytest.fail("Plan must not construct a client"))
    output = tmp_path / "reviews"
    module.main(["--dataset", str(dataset), "--run", str(run), "--output", str(output), "--plan-only"])
    assert json.loads(capsys.readouterr().out)["complete_predictions"] == 200
    assert not output.exists()


@pytest.mark.parametrize("change", ["partial", "index", "vector", "source", "catalog"])
def test_incomplete_or_changed_run_fails_before_review(tmp_path, change):
    dataset, run, root = fixture_run(tmp_path)
    if change == "partial":
        write_json(run / (fingerprint("0")[:24] + ".json"), {"task_id": "0", "complete": False})
    elif change == "index":
        (root / "CURRENT").write_text("different")
    elif change == "vector":
        (root / "generations/g/vectors.faiss").write_bytes(b"changed")
    elif change == "source":
        (dataset / "test.jsonl").write_text("changed published tasks")
    else:
        (root / "visuals/catalog.json").write_text("changed")
    with pytest.raises((ValueError, json.JSONDecodeError)):
        module.validate_run(dataset, run)

"""Development ablations must reject holdout and protected index destinations."""

import json

import pytest

from corecoder.rag.retrieval_experiment import main


def test_holdout_rejected_before_loading_models_or_corpus(tmp_path):
    tasks = tmp_path / "renamed-dev.jsonl"
    tasks.write_text(json.dumps({"split": "holdout"}) + "\n")
    with pytest.raises(ValueError, match="development tasks only"):
        main(["--tasks", str(tasks), "--corpus", str(tmp_path / "missing.json")])


def test_ablation_cannot_overwrite_its_baseline(tmp_path):
    tasks = tmp_path / "dev.jsonl"
    tasks.write_text(json.dumps({"split": "dev"}) + "\n")
    index = str(tmp_path / "protected")
    with pytest.raises(ValueError, match="must be distinct"):
        main(["--tasks", str(tasks), "--baseline-index", index, "--structure-index", index, "--skip-contextual"])

from types import SimpleNamespace

import pytest

from examples.research import process_article_pdfs as pipeline


def test_source_is_confined_to_paper_directory(tmp_path):
    root = tmp_path / "papers"
    root.mkdir()
    (root / "paper.pdf").write_bytes(b"pdf")
    assert pipeline.source_path(root, "paper.pdf") == (root / "paper.pdf").resolve()
    (tmp_path / "outside.pdf").write_bytes(b"pdf")
    with pytest.raises(ValueError, match="inside"):
        pipeline.source_path(root, "../outside.pdf")


def test_table_structure_flags_do_not_claim_semantic_correctness():
    assert pipeline.table_flags([]) == ["empty"]
    assert pipeline.table_flags([["a"], ["b"]]) == ["single_column"]
    assert pipeline.table_flags([["a", "b"], ["c"]]) == ["uneven_rows"]
    assert pipeline.table_flags([["Header", "Metric"], ["Model", "42"]]) == []


def test_cache_budget_and_html_escape(tmp_path, monkeypatch):
    root, output = tmp_path / "papers", tmp_path / "output"
    root.mkdir()
    (root / "paper.pdf").write_bytes(b"pdf")
    cases = [
        {
            "id": "sample",
            "file": "paper.pdf",
            "page": 1,
            "bbox": [0, 0, 10, 10],
            "kind": "architecture",
            "question": "Read labels",
        }
    ]

    def render(pdf, page, bbox, image):
        image.write_bytes(b"image")
        return {"image": str(image), "pdf_sha256": "source-v1", "bbox": bbox}

    calls = []

    def vision(*args, **kwargs):
        calls.append(1)
        return {"status": "returned", "answer": '{"label":"<script>untrusted</script>"}'}

    monkeypatch.setattr(pipeline, "render_region", render)
    monkeypatch.setattr(pipeline, "ask_vision", vision)
    config = SimpleNamespace()
    first = pipeline.process_cases(root, output, cases, config, max_calls=1)
    assert first["new_requests"] == 1 and not first["integrated_into_rag"]
    assert "&lt;script&gt;" in (output / "index.html").read_text()
    assert "<script>untrusted" not in (output / "index.html").read_text()
    second = pipeline.process_cases(root, output, cases, config, max_calls=0)
    assert second["cache_hits"] == 1 and len(calls) == 1
    cases[0]["question"] = "Changed question"
    third = pipeline.process_cases(root, output, cases, config, max_calls=0)
    assert third["cache_hits"] == 0 and "vision" not in third["rows"][0]

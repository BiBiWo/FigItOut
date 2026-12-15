import json

import pytest

from corecoder.rag.documents import Document, Paragraph, chunk_documents, count_tokens, load_documents


def _paper():
    return {
        "paper-1": {
            "title": "A real title",
            "abstract": "This is the abstract.",
            "full_text": [{"section_name": "Methods", "paragraphs": ["First paragraph.", "Second paragraph."]}],
            "qas": [{"question": "secret question", "answers": [{"answer": "SECRET ANSWER"}]}],
        }
    }


def test_qasper_whitelist_stable_source_and_gold_mapping(tmp_path):
    source = tmp_path / "corpus.json"
    data = _paper()
    source.write_text(json.dumps(data), encoding="utf-8")
    document = load_documents(source)[0]
    assert [p.paragraph_id for p in document.paragraphs] == ["abstract", "s0:p0", "s0:p1"]
    assert all(p.page is None for p in document.paragraphs)
    assert "SECRET" not in repr(document)
    data["paper-1"]["qas"] = [{"answer": "different labels"}]
    source.write_text(json.dumps(data), encoding="utf-8")
    assert load_documents(source)[0].source_version == document.source_version
    chunks = chunk_documents([document])
    assert len(chunks) == 2
    assert chunks[1].paragraph_ids == ["s0:p0", "s0:p1"]
    assert chunks[1].text == "First paragraph.\n\nSecond paragraph."


def test_markdown_preserves_code_and_heading_hierarchy(tmp_path):
    source = tmp_path / "paper.md"
    source.write_text(
        "# Title\n\nIntro.\n\n## Method\n\n```python\n# not a heading\n\nx = 1\n```\n\nConclusion.", encoding="utf-8"
    )
    doc = load_documents(source)[0]
    assert doc.title == "Title"
    assert doc.paragraphs[0].section == "Title"
    assert doc.paragraphs[1].section == "Title / Method"
    assert "# not a heading\n\nx = 1" in doc.paragraphs[1].text
    assert doc.paragraphs[-1].text == "Conclusion."


@pytest.mark.parametrize(
    "text",
    [
        "这是中文论文。🧑🏽‍💻模型保持字符完整！" * 150,
        "Long sentence with rare characters 𐍈 and café. " * 200,
        "a" * 5000,
        "<|endoftext|> must remain literal. " * 50,
    ],
)
def test_long_paragraph_chunking_is_unicode_lossless(text):
    doc = Document("doc", "Title", "source", "version", [Paragraph("p0", "Method", text)])
    chunks = chunk_documents([doc], max_tokens=32)
    assert len(chunks) > 1
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(chunk.token_count == count_tokens(chunk.text) <= 32 for chunk in chunks)
    assert all(chunk.paragraph_ids == ["p0"] for chunk in chunks)
    assert "\ufffd" not in "".join(chunk.text for chunk in chunks)
    assert chunks == chunk_documents([doc], max_tokens=32)
    assert {c.chunk_id for c in chunks}.isdisjoint(c.chunk_id for c in chunk_documents([doc], max_tokens=40))


def test_never_merge_sections_pages_or_documents():
    doc = Document(
        "doc",
        "Title",
        "source",
        "v1",
        [
            Paragraph("p0", "A", "One", 1),
            Paragraph("p1", "B", "Two", 1),
            Paragraph("p2", "B", "Three", 2),
        ],
    )
    chunks = chunk_documents([doc])
    assert len(chunks) == 3
    assert [c.page for c in chunks] == [1, 1, 2]
    with pytest.raises(ValueError, match="Duplicate document"):
        chunk_documents([doc, doc])


@pytest.mark.parametrize("limit", [0, -1, 7, True, 20.5])
def test_invalid_chunk_limit(limit):
    with pytest.raises(ValueError, match="max_tokens"):
        chunk_documents([], limit)


def test_reject_empty_and_evaluation_files(tmp_path):
    source = tmp_path / "empty.md"
    source.write_text("# Only a title\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No readable text"):
        load_documents(source)
    source = tmp_path / "eval.json"
    source.write_text(json.dumps({"question": "secret", "answer": "label"}), encoding="utf-8")
    with pytest.raises(TypeError, match="evaluation files"):
        load_documents(source)


def test_pdf_page_positions_and_empty_scan(tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    source = tmp_path / "text.pdf"
    writer = PdfWriter()
    for value in ["First page text", "Second page text"]:
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 200 Td ({value}) Tj ET".encode())
        page[NameObject("/Contents")] = stream
    writer.write(source)
    document = load_documents(source)[0]
    assert [p.page for p in document.paragraphs] == [1, 2]
    assert document.paragraphs[0].text == "First page text"
    blank = PdfWriter()
    blank.add_blank_page(width=300, height=300)
    blank.write(source)
    with pytest.raises(ValueError, match="OCR"):
        load_documents(source)

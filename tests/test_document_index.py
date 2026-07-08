import importlib.util
from pathlib import Path

import pytest

from pi_python_lite.document_index import (
    _resolve_backend_command,
    build_document_memory_documents,
    discover_document_files,
    parse_document,
)
from pi_python_lite.memory import normalize_memory_kind


def test_discover_document_files_supports_file_and_directory(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# Notes", encoding="utf-8")
    (tmp_path / "paper.pdf").write_text("fake pdf", encoding="utf-8")
    (tmp_path / "image.png").write_text("skip", encoding="utf-8")

    assert [path.name for path in discover_document_files(tmp_path)] == ["notes.md", "paper.pdf"]
    assert discover_document_files(tmp_path / "notes.md") == [tmp_path / "notes.md"]
    assert discover_document_files(tmp_path / "image.png") == []


def test_parse_text_document_reads_markdown(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("# Title\n\nhello document", encoding="utf-8")

    parsed = parse_document(path)

    assert parsed.parser == "text"
    assert parsed.text == "# Title\n\nhello document"
    assert parsed.truncated is False


def test_build_document_memory_documents_uses_document_kind(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("alpha beta gamma", encoding="utf-8")

    documents = build_document_memory_documents(path, chunk_size=200)

    assert len(documents) == 1
    assert documents[0].memory_kind == "document"
    assert documents[0].source == path.as_posix()
    assert "[document]" in documents[0].text
    assert documents[0].metadata["kind"] == "document_file"
    assert documents[0].metadata["parser"] == "text"
    assert documents[0].metadata["suffix"] == ".txt"


def test_pdf_parser_reports_missing_backend(tmp_path: Path) -> None:
    if importlib.util.find_spec("pypdf") is not None:
        pytest.skip("pypdf is installed in this environment")
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.4\n")

    with pytest.raises(RuntimeError, match="pypdf is not installed"):
        parse_document(path, parser="pypdf")


def test_memory_kind_accepts_document() -> None:
    assert normalize_memory_kind(" Document ") == "document"


def test_backend_command_template_strips_outer_quotes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MINERU_COMMAND", 'magic-pdf -p "{input}" -o "{output}"')

    command = _resolve_backend_command("MINERU_COMMAND", (), tmp_path / "paper.pdf", tmp_path / "out")

    assert command == ["magic-pdf", "-p", str(tmp_path / "paper.pdf"), "-o", str(tmp_path / "out")]

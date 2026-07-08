from pathlib import Path

from pi_python_lite.project_index import (
    DEFAULT_PROJECT_INCLUDE,
    build_project_memory_documents,
    discover_project_files,
    parse_pattern_list,
)


def test_parse_pattern_list_uses_default_when_empty() -> None:
    assert parse_pattern_list(None, ["README.md"]) == ["README.md"]
    assert parse_pattern_list("", ["README.md"]) == ["README.md"]
    assert parse_pattern_list("src/**/*.py, tests/**/*.py", []) == ["src/**/*.py", "tests/**/*.py"]


def test_discover_project_files_skips_generated_and_secret_files(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("readme", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=x", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('ok')", encoding="utf-8")
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp" / "scratch.py").write_text("print('skip')", encoding="utf-8")

    files = discover_project_files(tmp_path, include_patterns=DEFAULT_PROJECT_INCLUDE + [".env", "tmp/**/*.py"])

    assert [file.relative_path for file in files] == ["README.md", "src/app.py"]


def test_build_project_memory_documents_adds_project_metadata(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")

    documents = build_project_memory_documents(tmp_path, include_patterns=["src/**/*.py"], chunk_size=200)

    assert len(documents) == 1
    assert documents[0].memory_kind == "project"
    assert documents[0].source == "src/app.py"
    assert "[project file] src/app.py" in documents[0].text
    assert documents[0].metadata["kind"] == "project_file"
    assert documents[0].metadata["relative_path"] == "src/app.py"
    assert documents[0].metadata["truncated"] is False

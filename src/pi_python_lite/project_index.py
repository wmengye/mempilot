"""Project-context indexing helpers.

This layer turns source/docs/tests into project-kind memory documents. The
actual vector database logic stays in `memory.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .memory import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MemoryDocument,
    build_memory_documents,
)


DEFAULT_PROJECT_INCLUDE = ["README.md", "pyproject.toml", "src/**/*.py", "tests/**/*.py"]
DEFAULT_PROJECT_EXCLUDE = [
    ".env",
    ".env.*",
    ".git/**",
    ".mypy_cache/**",
    ".pi-python-lite/**",
    ".pytest_cache/**",
    ".ruff_cache/**",
    "__pycache__/**",
    "tmp/**",
    "node_modules/**",
    "dist/**",
    "build/**",
    "*.db",
    "*.jsonl",
    "*.pyc",
]
DEFAULT_PROJECT_MAX_FILE_CHARS = 80_000


@dataclass(frozen=True)
class ProjectFile:
    path: Path
    relative_path: str


def parse_pattern_list(value: str | None, default: list[str]) -> list[str]:
    if value is None:
        return list(default)
    selected = [item.strip() for item in value.split(",") if item.strip()]
    return selected or list(default)


def _matches_pattern(relative_path: str, pattern: str) -> bool:
    normalized = relative_path.replace("\\", "/")
    return Path(normalized).match(pattern) or Path(normalized).name == pattern


def _is_excluded(relative_path: str, patterns: list[str]) -> bool:
    parts = set(relative_path.replace("\\", "/").split("/"))
    if parts & {".git", ".pi-python-lite", "__pycache__", "tmp", "node_modules"}:
        return True
    return any(_matches_pattern(relative_path, pattern) for pattern in patterns)


def discover_project_files(
    root: str | Path,
    *,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
) -> list[ProjectFile]:
    """Find project text files to index."""
    project_root = Path(root).resolve()
    includes = include_patterns or DEFAULT_PROJECT_INCLUDE
    excludes = exclude_patterns or DEFAULT_PROJECT_EXCLUDE
    found: dict[str, Path] = {}

    for pattern in includes:
        for candidate in project_root.glob(pattern):
            if not candidate.is_file():
                continue
            relative = candidate.relative_to(project_root).as_posix()
            if _is_excluded(relative, excludes):
                continue
            found[relative] = candidate

    return [ProjectFile(path=path, relative_path=relative) for relative, path in sorted(found.items())]


def read_project_file(path: Path, *, max_chars: int = DEFAULT_PROJECT_MAX_FILE_CHARS) -> tuple[str, bool]:
    text = path.read_text(encoding="utf-8")
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars], True
    return text, False


def build_project_memory_documents(
    root: str | Path,
    *,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_file_chars: int = DEFAULT_PROJECT_MAX_FILE_CHARS,
) -> list[MemoryDocument]:
    """Build project-kind memory documents from source/docs/tests."""
    project_root = Path(root).resolve()
    documents: list[MemoryDocument] = []
    for project_file in discover_project_files(
        project_root,
        include_patterns=include_patterns,
        exclude_patterns=exclude_patterns,
    ):
        try:
            text, truncated = read_project_file(project_file.path, max_chars=max_file_chars)
        except UnicodeDecodeError:
            continue
        source_text = f"[project file] {project_file.relative_path}\n\n{text}"
        file_documents = build_memory_documents(
            source_text,
            source=project_file.relative_path,
            metadata={
                "kind": "project_file",
                "relative_path": project_file.relative_path,
                "truncated": truncated,
            },
            memory_kind="project",
            chunk_size=chunk_size,
            overlap=overlap,
        )
        documents.extend(file_documents)
    return documents

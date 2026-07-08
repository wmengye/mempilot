"""Document indexing helpers for RAG memory.

This module keeps document parsing separate from vector storage. Parsed text is
converted into `MemoryDocument` rows and the CLI decides where to index them.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .memory import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, MemoryDocument, build_memory_documents


DocumentParser = Literal["auto", "text", "pypdf", "pdfplumber", "mineru", "marker"]
SUPPORTED_DOCUMENT_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}
DEFAULT_DOCUMENT_MAX_CHARS = 300_000


@dataclass(frozen=True)
class ParsedDocument:
    path: Path
    text: str
    parser: str
    page_count: int | None = None
    truncated: bool = False


def discover_document_files(path: str | Path) -> list[Path]:
    """Return supported document files under a file or directory."""
    selected = Path(path)
    if selected.is_file():
        return [selected] if selected.suffix.lower() in SUPPORTED_DOCUMENT_EXTENSIONS else []
    if not selected.exists():
        raise FileNotFoundError(f"document path not found: {path}")
    files = [
        candidate
        for candidate in selected.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_DOCUMENT_EXTENSIONS
    ]
    return sorted(files, key=lambda file: file.as_posix().lower())


def parse_document(
    path: str | Path,
    *,
    parser: DocumentParser = "auto",
    max_chars: int = DEFAULT_DOCUMENT_MAX_CHARS,
) -> ParsedDocument:
    """Parse one supported document into plain text."""
    document_path = Path(path)
    suffix = document_path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        text = _read_text_document(document_path)
        text, truncated = _truncate_text(text, max_chars)
        return ParsedDocument(document_path, text=text, parser="text", truncated=truncated)
    if suffix == ".pdf":
        return _parse_pdf_document(document_path, parser=parser, max_chars=max_chars)
    raise ValueError(f"unsupported document extension: {document_path.suffix}")


def build_document_memory_documents(
    path: str | Path,
    *,
    parser: DocumentParser = "auto",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_chars: int = DEFAULT_DOCUMENT_MAX_CHARS,
) -> list[MemoryDocument]:
    """Build document-kind memory chunks from one file or a directory."""
    documents: list[MemoryDocument] = []
    for document_file in discover_document_files(path):
        parsed = parse_document(document_file, parser=parser, max_chars=max_chars)
        source_text = f"[document] {document_file.as_posix()}\nparser={parsed.parser}\n\n{parsed.text}"
        documents.extend(
            build_memory_documents(
                source_text,
                source=document_file.as_posix(),
                metadata={
                    "kind": "document_file",
                    "path": document_file.as_posix(),
                    "suffix": document_file.suffix.lower(),
                    "parser": parsed.parser,
                    "page_count": parsed.page_count,
                    "truncated": parsed.truncated,
                },
                memory_kind="document",
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    return documents


def _read_text_document(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="gbk")


def _truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars], True
    return text, False


def _parse_pdf_document(path: Path, *, parser: DocumentParser, max_chars: int) -> ParsedDocument:
    selected = parser.lower().strip()
    if selected == "text":
        raise ValueError("text parser only supports .txt/.md/.markdown files")
    if selected == "auto":
        errors: list[str] = []
        for candidate in ("pypdf", "pdfplumber", "mineru", "marker"):
            try:
                return _parse_pdf_document(path, parser=candidate, max_chars=max_chars)
            except RuntimeError as exc:
                errors.append(f"{candidate}: {exc}")
        raise RuntimeError("no PDF parser backend is available. Tried: " + "; ".join(errors))
    if selected == "pypdf":
        return _parse_pdf_with_pypdf(path, max_chars=max_chars)
    if selected == "pdfplumber":
        return _parse_pdf_with_pdfplumber(path, max_chars=max_chars)
    if selected == "mineru":
        return _parse_pdf_with_cli_backend(
            path,
            parser_name="mineru",
            env_var="MINERU_COMMAND",
            default_commands=(("magic-pdf", "-p", "{input}", "-o", "{output}"), ("mineru", "-p", "{input}", "-o", "{output}")),
            max_chars=max_chars,
        )
    if selected == "marker":
        return _parse_pdf_with_cli_backend(
            path,
            parser_name="marker",
            env_var="MARKER_COMMAND",
            default_commands=(("marker_single", "{input}", "--output_dir", "{output}"), ("marker", "{input}", "--output_dir", "{output}")),
            max_chars=max_chars,
        )
    raise ValueError("parser must be auto, text, pypdf, pdfplumber, mineru, or marker")


def _parse_pdf_with_pypdf(path: Path, *, max_chars: int) -> ParsedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("pypdf is not installed") from exc

    reader = PdfReader(str(path))
    parts = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            parts.append(f"[page {index}]\n{text.strip()}")
    content, truncated = _truncate_text("\n\n".join(parts), max_chars)
    return ParsedDocument(path, text=content, parser="pypdf", page_count=len(reader.pages), truncated=truncated)


def _parse_pdf_with_pdfplumber(path: Path, *, max_chars: int) -> ParsedDocument:
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("pdfplumber is not installed") from exc

    parts = []
    with pdfplumber.open(path) as pdf:
        for index, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                parts.append(f"[page {index}]\n{text.strip()}")
        page_count = len(pdf.pages)
    content, truncated = _truncate_text("\n\n".join(parts), max_chars)
    return ParsedDocument(path, text=content, parser="pdfplumber", page_count=page_count, truncated=truncated)


def _parse_pdf_with_cli_backend(
    path: Path,
    *,
    parser_name: str,
    env_var: str,
    default_commands: tuple[tuple[str, ...], ...],
    max_chars: int,
) -> ParsedDocument:
    with tempfile.TemporaryDirectory(prefix=f"pi-python-lite-{parser_name}-") as temp_dir:
        output_dir = Path(temp_dir)
        command = _resolve_backend_command(env_var, default_commands, path, output_dir)
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(f"{parser_name} failed with exit code {completed.returncode}: {detail}")
        text = _read_backend_output(output_dir)
        if not text.strip():
            raise RuntimeError(f"{parser_name} produced no readable markdown/text output")
        content, truncated = _truncate_text(text, max_chars)
        return ParsedDocument(path, text=content, parser=parser_name, truncated=truncated)


def _resolve_backend_command(
    env_var: str,
    default_commands: tuple[tuple[str, ...], ...],
    input_path: Path,
    output_dir: Path,
) -> list[str]:
    template = os.getenv(env_var)
    if template:
        parts = shlex.split(template, posix=os.name != "nt")
        return [
            _strip_outer_quotes(part.format(input=str(input_path), output=str(output_dir)))
            for part in parts
        ]

    for command in default_commands:
        executable = command[0]
        if shutil.which(executable):
            return [
                _strip_outer_quotes(part.format(input=str(input_path), output=str(output_dir)))
                for part in command
            ]
    names = ", ".join(command[0] for command in default_commands)
    raise RuntimeError(f"{env_var} is not set and none of these commands are available: {names}")


def _strip_outer_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"\"", "'"}:
        return value[1:-1]
    return value


def _read_backend_output(output_dir: Path) -> str:
    files = sorted(
        [
            path
            for path in output_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt"}
        ],
        key=lambda path: path.as_posix().lower(),
    )
    parts = []
    for path in files:
        try:
            text = _read_text_document(path).strip()
        except UnicodeDecodeError:
            continue
        if text:
            parts.append(f"[{path.relative_to(output_dir).as_posix()}]\n{text}")
    return "\n\n".join(parts)

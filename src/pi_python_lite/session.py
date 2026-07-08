"""会话持久化层。

这个模块是 pi 的 SessionManager 思想的 Python 简化版。
它用 JSONL 保存对话历史：

- 一行就是一条消息记录
- 追加写入简单、稳定
- 文件可以直接用文本编辑器查看

当前版本故意保持简单。
后续可以继续增加分支、会话名称、上下文压缩摘要、模型切换记录等能力。
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


Role = Literal["user", "assistant", "tool", "system"]
ACTIVE_SESSION_FILE = "current.txt"
DEFAULT_SESSION_FILE = "default.jsonl"


@dataclass
class SessionEntry:
    """一条被保存下来的会话记录。"""

    id: str
    role: Role
    content: str
    timestamp: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SessionFileInfo:
    """Compact metadata about one JSONL session file."""

    path: Path
    entry_count: int
    role_counts: dict[str, int]
    first_timestamp: float | None
    last_timestamp: float | None
    latest_role: Role | None
    latest_preview: str
    summary_path: Path
    summary_exists: bool


def _preview_text(text: str, limit: int = 80) -> str:
    """Collapse whitespace and trim text for one-line CLI previews."""
    preview = " ".join(text.split())
    if len(preview) <= limit:
        return preview
    return preview[: max(limit - 3, 0)] + "..."


def list_session_files(directory: str | Path) -> list[Path]:
    """Return JSONL session files under a directory, sorted by newest update first."""
    root = Path(directory)
    if not root.exists():
        return []
    return sorted(
        [path for path in root.glob("*.jsonl") if path.is_file()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def active_session_pointer_path(directory: str | Path) -> Path:
    """Return the file that stores the current default session path."""
    return Path(directory) / ACTIVE_SESSION_FILE


def default_session_path(directory: str | Path) -> Path:
    """Return the default session path for a session directory."""
    return Path(directory) / DEFAULT_SESSION_FILE


def get_active_session_path(directory: str | Path) -> Path:
    """Read the current default session path, falling back to default.jsonl."""
    pointer = active_session_pointer_path(directory)
    fallback = default_session_path(directory)
    if not pointer.exists():
        return fallback

    raw = pointer.read_text(encoding="utf-8").strip()
    if not raw:
        return fallback
    return Path(raw)


def set_active_session_path(session: str | Path, directory: str | Path) -> Path:
    """Persist which session should be used by default CLI commands."""
    path = Path(session)
    if not path.exists():
        raise FileNotFoundError(f"session not found: {session}")
    if not path.is_file():
        raise IsADirectoryError(f"session path is not a file: {session}")

    pointer = active_session_pointer_path(directory)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(path) + "\n", encoding="utf-8")
    return path


def inspect_session_file(path: str | Path) -> SessionFileInfo:
    """Read one session file and return summary metadata for listing commands."""
    store = JsonlSessionStore(path)
    entries = store.read_entries()
    role_counts = dict(Counter(entry.role for entry in entries))
    latest = entries[-1] if entries else None
    return SessionFileInfo(
        path=store.path,
        entry_count=len(entries),
        role_counts=role_counts,
        first_timestamp=entries[0].timestamp if entries else None,
        last_timestamp=latest.timestamp if latest else None,
        latest_role=latest.role if latest else None,
        latest_preview=_preview_text(latest.content) if latest else "",
        summary_path=store.summary_path,
        summary_exists=store.summary_path.exists(),
    )


def _copy_if_exists(source: Path, target: Path, *, overwrite: bool) -> bool:
    if not source.exists():
        return False
    if target.exists() and not overwrite:
        raise FileExistsError(f"target already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    return True


def copy_session(
    source: str | Path,
    target: str | Path,
    *,
    include_summary: bool = True,
    include_summary_state: bool = True,
    overwrite: bool = False,
) -> Path:
    """Copy a session JSONL file and optionally its summary sidecar files."""
    source_path = Path(source)
    target_path = Path(target)
    if not source_path.exists():
        raise FileNotFoundError(f"session not found: {source}")
    if not source_path.is_file():
        raise IsADirectoryError(f"session path is not a file: {source}")
    if target_path.exists() and not overwrite:
        raise FileExistsError(f"target already exists: {target}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(source_path.read_bytes())

    if include_summary:
        _copy_if_exists(source_path.with_suffix(".summary.md"), target_path.with_suffix(".summary.md"), overwrite=overwrite)
    if include_summary_state:
        _copy_if_exists(
            source_path.with_suffix(".summary.state.json"),
            target_path.with_suffix(".summary.state.json"),
            overwrite=overwrite,
        )

    return target_path


def fork_session(
    source: str | Path,
    target: str | Path,
    *,
    entry_id: str | None = None,
    entry_index: int | None = None,
    position: Literal["before", "at"] = "at",
    include_summary: bool = False,
    overwrite: bool = False,
) -> Path:
    """Create a new session containing entries up to a selected entry."""
    if entry_id and entry_index is not None:
        raise ValueError("use either entry_id or entry_index, not both")
    if position not in {"before", "at"}:
        raise ValueError("position must be 'before' or 'at'")

    source_store = JsonlSessionStore(source)
    if not source_store.path.exists():
        raise FileNotFoundError(f"session not found: {source}")
    entries = source_store.read_entries()

    if entry_id is None and entry_index is None:
        cutoff = len(entries)
    elif entry_index is not None:
        if entry_index < 1 or entry_index > len(entries):
            raise ValueError("entry_index is out of range")
        cutoff = entry_index
    else:
        matches = [index for index, entry in enumerate(entries, start=1) if entry.id == entry_id]
        if not matches:
            raise ValueError(f"entry_id not found: {entry_id}")
        cutoff = matches[0]

    if position == "before" and cutoff > 0:
        cutoff -= 1

    target_path = Path(target)
    if target_path.exists() and not overwrite:
        raise FileExistsError(f"target already exists: {target}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as f:
        for entry in entries[:cutoff]:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    if include_summary:
        _copy_if_exists(
            source_store.path.with_suffix(".summary.md"),
            target_path.with_suffix(".summary.md"),
            overwrite=overwrite,
        )

    return target_path


def filter_session_entries(
    entries: list[SessionEntry],
    *,
    role: Role | None = None,
    limit: int | None = None,
) -> list[SessionEntry]:
    """Filter session entries for display."""
    selected = [entry for entry in entries if role is None or entry.role == role]
    if limit is not None and limit > 0:
        selected = selected[-limit:]
    return selected


def format_session_entry(
    entry: SessionEntry,
    *,
    index: int,
    max_chars: int = 1000,
    include_metadata: bool = True,
) -> str:
    """Format one session entry as readable text for the CLI."""
    content = entry.content
    if max_chars > 0 and len(content) > max_chars:
        content = content[:max_chars] + "\n[content truncated]"

    lines = [f"[{index}] {entry.role} id={entry.id}", content]
    if include_metadata and entry.metadata:
        lines.append("metadata=" + json.dumps(entry.metadata, ensure_ascii=False, sort_keys=True))
    return "\n".join(lines)


def _format_timestamp(timestamp: float) -> str:
    """Format a Unix timestamp for exported Markdown."""
    return datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")


def format_session_markdown(
    entries: list[SessionEntry],
    *,
    title: str = "Session Export",
    summary: str = "",
    include_metadata: bool = True,
) -> str:
    """Format session entries as Markdown for review or sharing."""
    lines = [f"# {title}", "", f"- Entries: {len(entries)}"]
    if entries:
        lines.append(f"- First: {_format_timestamp(entries[0].timestamp)}")
        lines.append(f"- Last: {_format_timestamp(entries[-1].timestamp)}")
    lines.append("")

    if summary.strip():
        lines.extend(["## Summary", "", summary.strip(), ""])

    lines.append("## Entries")
    lines.append("")
    if not entries:
        lines.append("(no entries)")
        lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    for index, entry in enumerate(entries, start=1):
        lines.extend(
            [
                f"### {index}. {entry.role}",
                "",
                f"- id: `{entry.id}`",
                f"- timestamp: `{_format_timestamp(entry.timestamp)}`",
                "",
                entry.content.strip() or "(empty)",
                "",
            ]
        )
        if include_metadata and entry.metadata:
            lines.extend(
                [
                    "Metadata:",
                    "",
                    "```json",
                    json.dumps(entry.metadata, ensure_ascii=False, indent=2, sort_keys=True),
                    "```",
                    "",
                ]
            )

    return "\n".join(lines).rstrip() + "\n"


def export_session_to_markdown(
    source: str | Path,
    target: str | Path,
    *,
    role: Role | None = None,
    limit: int | None = None,
    include_summary: bool = True,
    include_metadata: bool = True,
    overwrite: bool = False,
) -> Path:
    """Export a JSONL session to a readable Markdown file."""
    store = JsonlSessionStore(source)
    if not store.path.exists():
        raise FileNotFoundError(f"session not found: {source}")

    target_path = Path(target)
    if target_path.exists() and not overwrite:
        raise FileExistsError(f"target already exists: {target}")

    entries = filter_session_entries(store.read_entries(), role=role, limit=limit)
    summary = store.read_summary() if include_summary else ""
    markdown = format_session_markdown(
        entries,
        title=f"Session Export: {store.path}",
        summary=summary,
        include_metadata=include_metadata,
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(markdown, encoding="utf-8")
    return target_path


class JsonlSessionStore:
    """负责向 JSONL 文件追加和读取会话记录。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path = self.path.with_suffix(".summary.md")

    def append(self, role: Role, content: str, **metadata: Any) -> SessionEntry:
        """向 session 文件追加一条消息记录。"""
        entry = SessionEntry(
            id=str(uuid.uuid4()),
            role=role,
            content=content,
            timestamp=time.time(),
            metadata=metadata,
        )
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        return entry

    def read_entries(self) -> list[SessionEntry]:
        """从磁盘读取所有有效的 session 记录。"""
        if not self.path.exists():
            return []

        entries: list[SessionEntry] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                entries.append(
                    SessionEntry(
                        id=raw["id"],
                        role=raw["role"],
                        content=raw["content"],
                        timestamp=raw["timestamp"],
                        metadata=raw.get("metadata", {}),
                    )
                )
        return entries

    def to_messages(self) -> list[dict[str, str]]:
        """把 session 记录转换成简单的 role/content 消息列表。"""
        return [{"role": entry.role, "content": entry.content} for entry in self.read_entries()]

    def to_langchain_messages(self, limit: int = 20) -> list[BaseMessage]:
        """把最近的 session 记录转换成 LangChain messages，作为短期记忆。"""
        if limit < 1:
            return []

        entries = [entry for entry in self.read_entries() if entry.role in {"system", "user", "assistant"}]
        selected_entries = entries[-limit:]
        messages: list[BaseMessage] = []

        for entry in selected_entries:
            if entry.role == "system":
                messages.append(SystemMessage(content=entry.content))
            elif entry.role == "user":
                messages.append(HumanMessage(content=entry.content))
            elif entry.role == "assistant":
                messages.append(AIMessage(content=entry.content))

        return messages

    def read_summary(self) -> str:
        """读取本 session 的摘要记忆。"""
        if not self.summary_path.exists():
            return ""
        return self.summary_path.read_text(encoding="utf-8").strip()

    def write_summary(self, content: str) -> None:
        """写入或覆盖本 session 的摘要记忆。"""
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.write_text(content.strip() + "\n", encoding="utf-8")

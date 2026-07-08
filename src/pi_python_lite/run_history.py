"""Local run history for agent executions.

Sessions keep the conversation. Run records keep the execution trace for one
`ask` call so local debugging does not depend on LangSmith.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal


DEFAULT_RUNS_DIR = Path(".pi-python-lite") / "runs"
RunStatus = Literal["success", "error"]


@dataclass(frozen=True)
class RunRecord:
    id: str
    timestamp: float
    status: RunStatus
    prompt: str
    answer: str
    session: str
    duration_ms: int
    options: dict[str, Any]
    summary: dict[str, Any]
    rag: dict[str, Any]
    auto_index: dict[str, Any]
    langsmith: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    error: str | None = None


@dataclass(frozen=True)
class RunFileInfo:
    path: Path
    id: str
    timestamp: float
    status: RunStatus
    prompt_preview: str
    session: str
    duration_ms: int
    tool_call_count: int


def _preview_text(text: str, limit: int = 80) -> str:
    preview = " ".join(text.split())
    if len(preview) <= limit:
        return preview
    return preview[: max(limit - 3, 0)] + "..."


def new_run_id(timestamp: float | None = None) -> str:
    selected = timestamp if timestamp is not None else time.time()
    stamp = datetime.fromtimestamp(selected).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def run_record_path(run_id: str, directory: str | Path = DEFAULT_RUNS_DIR) -> Path:
    return Path(directory) / f"{run_id}.json"


def write_run_record(record: RunRecord, directory: str | Path = DEFAULT_RUNS_DIR) -> Path:
    path = run_record_path(record.id, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(record), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _record_from_dict(raw: dict[str, Any]) -> RunRecord:
    return RunRecord(
        id=str(raw["id"]),
        timestamp=float(raw["timestamp"]),
        status=raw["status"],
        prompt=str(raw["prompt"]),
        answer=str(raw.get("answer", "")),
        session=str(raw.get("session", "")),
        duration_ms=int(raw.get("duration_ms", 0)),
        options=dict(raw.get("options", {})),
        summary=dict(raw.get("summary", {})),
        rag=dict(raw.get("rag", {})),
        auto_index=dict(raw.get("auto_index", {})),
        langsmith=dict(raw.get("langsmith", {})),
        tool_calls=list(raw.get("tool_calls", [])),
        error=raw.get("error"),
    )


def read_run_record(run: str | Path, directory: str | Path = DEFAULT_RUNS_DIR) -> RunRecord:
    selected = Path(run)
    if not selected.exists():
        selected = run_record_path(str(run), directory)
    if not selected.exists():
        raise FileNotFoundError(f"run record not found: {run}")
    raw = json.loads(selected.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("run record must contain a JSON object")
    return _record_from_dict(raw)


def list_run_records(directory: str | Path = DEFAULT_RUNS_DIR) -> list[RunFileInfo]:
    root = Path(directory)
    if not root.exists():
        return []

    infos: list[RunFileInfo] = []
    for path in root.glob("*.json"):
        if not path.is_file():
            continue
        try:
            record = read_run_record(path, directory)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
        infos.append(
            RunFileInfo(
                path=path,
                id=record.id,
                timestamp=record.timestamp,
                status=record.status,
                prompt_preview=_preview_text(record.prompt),
                session=record.session,
                duration_ms=record.duration_ms,
                tool_call_count=len(record.tool_calls),
            )
        )
    return sorted(infos, key=lambda info: info.timestamp, reverse=True)


def format_run_record(record: RunRecord, *, max_chars: int = 2000) -> str:
    data = asdict(record)
    for key in ("prompt", "answer"):
        value = data.get(key)
        if isinstance(value, str) and max_chars > 0 and len(value) > max_chars:
            data[key] = value[:max_chars] + "\n[content truncated]"
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)

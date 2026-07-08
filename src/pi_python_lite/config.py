"""Project-level configuration for pi-python-lite.

Secrets such as API keys should stay in `.env`. This module stores non-secret
defaults that would otherwise make CLI commands long and repetitive.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path(".pi-python-lite") / "config.json"
TOOL_POLICY_VALUES = {"ask", "auto", "deny"}


@dataclass(frozen=True)
class PiPythonLiteConfig:
    model: str | None = None
    base_url: str | None = None
    memory_limit: int | None = None
    memory_uri: str | None = None
    memory_collection: str | None = None
    embedding_provider: str | None = None
    embedding_dimension: int | None = None
    rag_limit: int | None = None
    rag_kind: str | None = None
    rag_auto_index: bool | None = None
    rag_index_kind: str | None = None
    rag_index_tools: bool | None = None
    rag_dedupe: bool | None = None
    summary_threshold: int | None = None
    summary_keep_recent: int | None = None
    auto_summary: bool | None = None
    langsmith_tracing: bool | None = None
    langsmith_project: str | None = None
    langsmith_endpoint: str | None = None
    tool_policy: str | None = None
    tool_write_policy: str | None = None
    tool_command_policy: str | None = None
    tool_destructive_policy: str | None = None
    tool_allow: list[str] | None = None
    tool_deny: list[str] | None = None
    project_root: str | None = None
    project_include: list[str] | None = None
    project_exclude: list[str] | None = None
    project_rag: bool | None = None
    project_rag_limit: int | None = None
    mcp_enabled: bool | None = None
    mcp_servers: list[dict[str, Any]] | None = None
    skills_dir: str | None = None
    skills: list[str] | None = None


def _positive_int(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _optional_str(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    stripped = value.strip()
    return stripped or None


def _optional_bool(name: str, value: Any) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _optional_policy(name: str, value: Any) -> str | None:
    selected = _optional_str(name, value)
    if selected is None:
        return None
    if selected not in TOOL_POLICY_VALUES:
        raise ValueError(f"{name} must be one of: ask, auto, deny")
    return selected


def _optional_str_list(name: str, value: Any) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of strings")
    selected: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"{name} must be a list of strings")
        stripped = item.strip()
        if stripped:
            selected.append(stripped)
    return selected or None


def _optional_dict_list(name: str, value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of objects")
    selected: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"{name} must be a list of objects")
        selected.append(dict(item))
    return selected or None


def config_from_dict(raw: dict[str, Any]) -> PiPythonLiteConfig:
    """Validate a raw JSON object and convert it to config."""
    return PiPythonLiteConfig(
        model=_optional_str("model", raw.get("model")),
        base_url=_optional_str("base_url", raw.get("base_url")),
        memory_limit=_non_negative_int("memory_limit", raw.get("memory_limit")),
        memory_uri=_optional_str("memory_uri", raw.get("memory_uri")),
        memory_collection=_optional_str("memory_collection", raw.get("memory_collection")),
        embedding_provider=_optional_str("embedding_provider", raw.get("embedding_provider")),
        embedding_dimension=_positive_int("embedding_dimension", raw.get("embedding_dimension")),
        rag_limit=_positive_int("rag_limit", raw.get("rag_limit")),
        rag_kind=_optional_str("rag_kind", raw.get("rag_kind")),
        rag_auto_index=_optional_bool("rag_auto_index", raw.get("rag_auto_index")),
        rag_index_kind=_optional_str("rag_index_kind", raw.get("rag_index_kind")),
        rag_index_tools=_optional_bool("rag_index_tools", raw.get("rag_index_tools")),
        rag_dedupe=_optional_bool("rag_dedupe", raw.get("rag_dedupe")),
        summary_threshold=_positive_int("summary_threshold", raw.get("summary_threshold")),
        summary_keep_recent=_non_negative_int("summary_keep_recent", raw.get("summary_keep_recent")),
        auto_summary=_optional_bool("auto_summary", raw.get("auto_summary")),
        langsmith_tracing=_optional_bool("langsmith_tracing", raw.get("langsmith_tracing")),
        langsmith_project=_optional_str("langsmith_project", raw.get("langsmith_project")),
        langsmith_endpoint=_optional_str("langsmith_endpoint", raw.get("langsmith_endpoint")),
        tool_policy=_optional_policy("tool_policy", raw.get("tool_policy")),
        tool_write_policy=_optional_policy("tool_write_policy", raw.get("tool_write_policy")),
        tool_command_policy=_optional_policy("tool_command_policy", raw.get("tool_command_policy")),
        tool_destructive_policy=_optional_policy("tool_destructive_policy", raw.get("tool_destructive_policy")),
        tool_allow=_optional_str_list("tool_allow", raw.get("tool_allow")),
        tool_deny=_optional_str_list("tool_deny", raw.get("tool_deny")),
        project_root=_optional_str("project_root", raw.get("project_root")),
        project_include=_optional_str_list("project_include", raw.get("project_include")),
        project_exclude=_optional_str_list("project_exclude", raw.get("project_exclude")),
        project_rag=_optional_bool("project_rag", raw.get("project_rag")),
        project_rag_limit=_positive_int("project_rag_limit", raw.get("project_rag_limit")),
        mcp_enabled=_optional_bool("mcp_enabled", raw.get("mcp_enabled")),
        mcp_servers=_optional_dict_list("mcp_servers", raw.get("mcp_servers")),
        skills_dir=_optional_str("skills_dir", raw.get("skills_dir")),
        skills=_optional_str_list("skills", raw.get("skills")),
    )


def config_to_dict(config: PiPythonLiteConfig, *, include_none: bool = False) -> dict[str, Any]:
    """Convert config to a JSON-serializable dict."""
    data = asdict(config)
    if include_none:
        return data
    return {key: value for key, value in data.items() if value is not None}


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> PiPythonLiteConfig:
    """Load config from disk, returning an empty config when no file exists."""
    config_path = Path(path)
    if not config_path.exists():
        return PiPythonLiteConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("config file must contain a JSON object")
    return config_from_dict(raw)


def write_config(
    config: PiPythonLiteConfig,
    path: str | Path = DEFAULT_CONFIG_PATH,
    *,
    overwrite: bool = False,
) -> Path:
    """Write config to disk."""
    config_path = Path(path)
    if config_path.exists() and not overwrite:
        raise FileExistsError(f"config already exists: {config_path}")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(config_to_dict(config), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return config_path

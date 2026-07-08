"""命令行接口层。

这个模块是 pi 的 CLI/print mode 的 Python 简化版。
它暴露四个命令：

- ask：运行一次 LangGraph agent，并保存本轮问答
- read/write/bash/list/find/grep/weather：直接调用工具函数，方便学习和调试
"""

from __future__ import annotations

import json
import os
import shlex
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import DEFAULT_CONFIG_PATH, PiPythonLiteConfig, config_to_dict, load_config, write_config
from .doctor import doctor_exit_code, run_doctor
from .document_index import (
    DEFAULT_DOCUMENT_MAX_CHARS,
    build_document_memory_documents,
    discover_document_files,
)
from .graph import AgentTrace, PermissionDecision, ToolTrace, run_agent_stream, run_agent_with_trace
from .memory import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_COLLECTION,
    DEFAULT_RAG_LIMIT,
    MilvusMemoryStore,
    build_memory_documents,
    build_session_memory_documents,
    build_turn_memory_documents,
    create_embedding_provider,
    format_rag_context,
    normalize_memory_kind,
)
from .mcp import MCPError, load_mcp_tool_definitions
from .observability import configure_langsmith
from .project_index import (
    DEFAULT_PROJECT_EXCLUDE,
    DEFAULT_PROJECT_INCLUDE,
    DEFAULT_PROJECT_MAX_FILE_CHARS,
    build_project_memory_documents,
    discover_project_files,
    parse_pattern_list,
)
from .run_history import (
    DEFAULT_RUNS_DIR,
    RunRecord,
    format_run_record,
    list_run_records,
    new_run_id,
    read_run_record,
    write_run_record,
)
from .session import (
    JsonlSessionStore,
    copy_session,
    export_session_to_markdown,
    filter_session_entries,
    fork_session,
    format_session_entry,
    get_active_session_path,
    inspect_session_file,
    list_session_files,
    set_active_session_path,
)
from .skills import (
    DEFAULT_SKILLS_DIR,
    discover_skills,
    format_skills_context,
    load_selected_skills,
    skill_to_dict,
    write_skill_template,
)
from .summary import (
    DEFAULT_SUMMARY_KEEP_RECENT,
    DEFAULT_SUMMARY_THRESHOLD,
    SummaryCompressionResult,
    compress_summary_if_needed,
)
from .tool_policy import ToolPermissionPolicy, format_tool_policy, policy_from_config, resolve_tool_policy
from .tool_registry import ToolDefinition
from .tools import TOOL_DEFINITIONS, edit_file, find_files, get_weather, grep_text, list_files, read_file, run_bash, write_file

app = typer.Typer(help="A small Python + LangGraph agent inspired by pi.")
console = Console()


def _app_config() -> PiPythonLiteConfig:
    """Load non-secret CLI defaults from config.json."""
    return load_config()


def _safe_print_text(text: str) -> None:
    """Print text even on legacy Windows consoles that cannot encode emoji."""
    encoding = getattr(console.file, "encoding", None) or "utf-8"
    console.file.write(text.encode(encoding, errors="replace").decode(encoding, errors="replace") + "\n")


def _safe_write_text(text: str) -> None:
    """Write streaming text without adding a newline."""
    encoding = getattr(console.file, "encoding", None) or "utf-8"
    console.file.write(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))
    console.file.flush()


def _default_session_path() -> Path:
    """默认 JSONL session 文件位置。"""
    return get_active_session_path(Path(".pi-python-lite") / "sessions")


def _default_memory_uri() -> str:
    """默认 Milvus Lite 数据库文件位置。"""
    return _app_config().memory_uri or str(Path(".pi-python-lite") / "memory.db")


def _default_memory_limit() -> int:
    return _app_config().memory_limit if _app_config().memory_limit is not None else 20


def _default_memory_collection() -> str:
    return _app_config().memory_collection or DEFAULT_COLLECTION


def _default_embedding_provider() -> str:
    return _app_config().embedding_provider or "openai"


def _default_embedding_dimension() -> Optional[int]:
    return _app_config().embedding_dimension


def _default_rag_limit() -> int:
    return _app_config().rag_limit or DEFAULT_RAG_LIMIT


def _default_rag_kind() -> Optional[str]:
    return _app_config().rag_kind


def _default_rag_auto_index() -> bool:
    return bool(_app_config().rag_auto_index) if _app_config().rag_auto_index is not None else False


def _default_rag_index_kind() -> str:
    return _app_config().rag_index_kind or "conversation"


def _default_rag_index_tools() -> bool:
    return bool(_app_config().rag_index_tools) if _app_config().rag_index_tools is not None else False


def _default_rag_dedupe() -> bool:
    return bool(_app_config().rag_dedupe) if _app_config().rag_dedupe is not None else True


def _default_auto_summary() -> bool:
    return bool(_app_config().auto_summary) if _app_config().auto_summary is not None else True


def _default_summary_threshold() -> int:
    return _app_config().summary_threshold or DEFAULT_SUMMARY_THRESHOLD


def _default_summary_keep_recent() -> Optional[int]:
    return _app_config().summary_keep_recent


def _default_project_root() -> str:
    return _app_config().project_root or "."


def _default_project_include() -> str:
    return ",".join(_app_config().project_include or DEFAULT_PROJECT_INCLUDE)


def _default_project_exclude() -> str:
    return ",".join(_app_config().project_exclude or DEFAULT_PROJECT_EXCLUDE)


def _default_project_rag() -> bool:
    return bool(_app_config().project_rag) if _app_config().project_rag is not None else False


def _default_project_rag_limit() -> int:
    return _app_config().project_rag_limit or _default_rag_limit()


def _default_mcp_enabled() -> bool:
    return bool(_app_config().mcp_enabled) if _app_config().mcp_enabled is not None else False


def _default_skills_dir() -> str:
    return _app_config().skills_dir or str(DEFAULT_SKILLS_DIR)


def _default_skills() -> Optional[str]:
    values = _app_config().skills
    return ",".join(values) if values else None


def _default_tool_policy() -> str:
    return _app_config().tool_policy or "ask"


def _default_tool_write_policy() -> Optional[str]:
    return _app_config().tool_write_policy


def _default_tool_command_policy() -> Optional[str]:
    return _app_config().tool_command_policy


def _default_tool_destructive_policy() -> Optional[str]:
    return _app_config().tool_destructive_policy


def _default_tool_allow() -> Optional[str]:
    values = _app_config().tool_allow
    return ",".join(values) if values else None


def _default_tool_deny() -> Optional[str]:
    values = _app_config().tool_deny
    return ",".join(values) if values else None


def _parse_tool_names(value: Optional[str]) -> list[str] | None:
    if value is None:
        return None
    names = [item.strip() for item in value.split(",") if item.strip()]
    return names or None


def _parse_skill_names(value: Optional[str]) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _validate_tool_policy_value(name: str, value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    if value not in {"ask", "auto", "deny"}:
        raise typer.BadParameter(f"{name} must be one of: ask, auto, deny")
    return value


def _tool_policy_from_options(
    *,
    tool_policy: str,
    tool_write_policy: Optional[str],
    tool_command_policy: Optional[str],
    tool_destructive_policy: Optional[str],
    tool_allow: Optional[str],
    tool_deny: Optional[str],
) -> ToolPermissionPolicy:
    selected = PiPythonLiteConfig(
        tool_policy=_validate_tool_policy_value("tool_policy", tool_policy),
        tool_write_policy=_validate_tool_policy_value("tool_write_policy", tool_write_policy),
        tool_command_policy=_validate_tool_policy_value("tool_command_policy", tool_command_policy),
        tool_destructive_policy=_validate_tool_policy_value("tool_destructive_policy", tool_destructive_policy),
        tool_allow=_parse_tool_names(tool_allow),
        tool_deny=_parse_tool_names(tool_deny),
    )
    return policy_from_config(selected)


def _format_tool_args(args: dict) -> str:
    """把工具参数格式化成适合命令行确认的 JSON 文本。"""
    text = json.dumps(args, ensure_ascii=False, indent=2)
    if len(text) > 2000:
        return text[:2000] + "\n\n[参数过长，已截断显示]"
    return text


def _confirm_tool_permission(definition: ToolDefinition, args: dict) -> PermissionDecision:
    """危险工具执行前询问用户是否允许。"""
    console.print(
        Panel(
            _format_tool_args(args),
            title=f"危险工具请求: {definition.name} ({definition.danger_level})",
            border_style="red",
        )
    )
    console.print("请选择：y=是，n=否，a=本轮后续同名工具默认是")

    while True:
        choice = typer.prompt("是否允许执行", default="n").strip().lower()
        if choice in {"y", "yes", "是"}:
            return "allow"
        if choice in {"n", "no", "否"}:
            return "deny"
        if choice in {"a", "all", "always"}:
            return "allow_always"
        console.print("请输入 y、n 或 a。")


def _policy_permission_callback(policy: ToolPermissionPolicy):
    def decide(definition: ToolDefinition, args: dict) -> PermissionDecision:
        action = resolve_tool_policy(definition, policy)
        if action == "auto":
            return "allow"
        if action == "deny":
            return "deny_by_policy"
        return _confirm_tool_permission(definition, args)

    return decide


def _tool_trace_metadata(tool_call: ToolTrace, sequence: int) -> dict:
    """把一次工具调用整理成适合写入 session metadata 的结构。"""
    return {
        "tool_name": tool_call.name,
        "args": tool_call.args,
        "permission": tool_call.permission,
        "sequence": sequence,
    }


def _tool_trace_summaries(tool_calls: list[ToolTrace]) -> list[dict]:
    """生成本轮 assistant 记录可以携带的工具调用摘要。"""
    return [_tool_trace_metadata(tool_call, index) for index, tool_call in enumerate(tool_calls, start=1)]


def _append_tool_traces(store: JsonlSessionStore, tool_calls: list[ToolTrace]) -> None:
    """把本轮工具调用写入 session，形成可审计的 tool 日志。"""
    for index, tool_call in enumerate(tool_calls, start=1):
        store.append(
            "tool",
            tool_call.result,
            **_tool_trace_metadata(tool_call, index),
        )


def _load_rag_context(
    prompt: str,
    *,
    enabled: bool,
    memory_uri: str | Path,
    collection: str,
    embedding_provider_name: str,
    embedding_dimension: Optional[int],
    limit: int,
    memory_kind: Optional[str],
) -> tuple[str, str | None]:
    """按需从 Milvus 加载第三层 RAG 记忆。"""
    if not enabled:
        return "", None
    try:
        embedding_provider = create_embedding_provider(embedding_provider_name, dimension=embedding_dimension)
        store = MilvusMemoryStore(
            uri=memory_uri,
            collection_name=collection,
            dimension=embedding_provider.dimension,
        )
        selected_kind = normalize_memory_kind(memory_kind) if memory_kind else None
        results = store.search(
            prompt,
            embedding_provider=embedding_provider,
            limit=limit,
            memory_kind=selected_kind,
        )
        return format_rag_context(results), None
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"


def _join_contexts(*contexts: str) -> str:
    return "\n\n".join(context.strip() for context in contexts if context.strip())


def _join_errors(*errors: str | None) -> str | None:
    selected = [error for error in errors if error]
    return "; ".join(selected) if selected else None


def _index_rag_turn_memory(
    *,
    enabled: bool,
    prompt: str,
    answer: str,
    session: Path,
    tool_calls: list[dict],
    include_tools: bool,
    memory_uri: str | Path,
    collection: str,
    embedding_provider_name: str,
    embedding_dimension: Optional[int],
    chunk_size: int,
    chunk_overlap: int,
    memory_kind: str,
    dedupe: bool,
) -> tuple[int, str | None]:
    """按需把本轮 ask 结果写入第三层 RAG 记忆。"""
    if not enabled:
        return 0, None
    try:
        provider = create_embedding_provider(embedding_provider_name, dimension=embedding_dimension)
        store = MilvusMemoryStore(
            uri=memory_uri,
            collection_name=collection,
            dimension=provider.dimension,
        )
        documents = build_turn_memory_documents(
            prompt=prompt,
            answer=answer,
            source=str(session),
            tool_calls=tool_calls,
            include_tools=include_tools,
            memory_kind=normalize_memory_kind(memory_kind),
            chunk_size=chunk_size,
            overlap=chunk_overlap,
        )
        return store.add_documents(documents, provider, dedupe=dedupe), None
    except Exception as exc:
        return 0, f"{type(exc).__name__}: {exc}"


def _run_summary_compression(
    store: JsonlSessionStore,
    *,
    enabled: bool,
    threshold: int,
    keep_recent: int,
    force: bool = False,
) -> tuple[SummaryCompressionResult | None, str | None]:
    """按需运行第二层摘要自动压缩。"""
    if not enabled:
        return None, None
    try:
        return (
            compress_summary_if_needed(
                store,
                threshold=threshold,
                keep_recent=keep_recent,
                force=force,
            ),
            None,
        )
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _summary_result_metadata(result: SummaryCompressionResult | None, error: str | None) -> dict:
    if result is None:
        return {"result": None, "error": error}
    return {
        "result": {
            "status": result.status,
            "summarized_count": result.summarized_count,
            "kept_recent_count": result.kept_recent_count,
            "last_summarized_entry_id": result.last_summarized_entry_id,
            "reason": result.reason,
        },
        "error": error,
    }


def _langsmith_metadata(status) -> dict:
    if status is None:
        return {}
    return {
        "tracing": status.tracing,
        "project": status.project,
        "endpoint": status.endpoint,
        "api_key_present": status.api_key_present,
    }


def _effective_model_metadata() -> dict:
    config = _app_config()
    return {
        "model": config.model or os.getenv("OPENAI_MODEL") or os.getenv("DEEPSEEK_MODEL") or "gpt-4o-mini",
        "base_url": config.base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL"),
    }


def _ask_run_options(
    *,
    session: Path,
    memory_limit: int,
    rag: bool,
    rag_limit: int,
    memory_uri: str,
    memory_collection: str,
    embedding_provider: str,
    embedding_dimension: Optional[int],
    rag_kind: Optional[str],
    project_rag: bool,
    project_rag_limit: int,
    rag_auto_index: bool,
    rag_index_kind: str,
    rag_dedupe: bool,
    rag_index_tools: bool,
    rag_index_chunk_size: int,
    rag_index_chunk_overlap: int,
    auto_summary: bool,
    summary_threshold: int,
    summary_keep_recent: Optional[int],
    summary_force: bool,
    tool_policy: ToolPermissionPolicy,
    stream: bool,
    mcp: bool,
    mcp_tool_count: int,
    mcp_error: str | None,
    skills_dir: str,
    skills: list[str],
    skills_error: str | None,
) -> dict:
    return {
        **_effective_model_metadata(),
        "session": str(session),
        "memory_limit": memory_limit,
        "rag": rag,
        "rag_limit": rag_limit,
        "memory_uri": memory_uri,
        "memory_collection": memory_collection,
        "embedding_provider": embedding_provider,
        "embedding_dimension": embedding_dimension,
        "rag_kind": rag_kind,
        "project_rag": project_rag,
        "project_rag_limit": project_rag_limit,
        "rag_auto_index": rag_auto_index,
        "rag_index_kind": rag_index_kind,
        "rag_dedupe": rag_dedupe,
        "rag_index_tools": rag_index_tools,
        "rag_index_chunk_size": rag_index_chunk_size,
        "rag_index_chunk_overlap": rag_index_chunk_overlap,
        "auto_summary": auto_summary,
        "summary_threshold": summary_threshold,
        "summary_keep_recent": summary_keep_recent,
        "summary_force": summary_force,
        "stream": stream,
        "tool_policy": tool_policy.default,
        "tool_write_policy": tool_policy.write,
        "tool_command_policy": tool_policy.command,
        "tool_destructive_policy": tool_policy.destructive,
        "tool_allow": sorted(tool_policy.allow),
        "tool_deny": sorted(tool_policy.deny),
        "mcp": mcp,
        "mcp_tool_count": mcp_tool_count,
        "mcp_error": mcp_error,
        "skills_dir": skills_dir,
        "skills": skills,
        "skills_error": skills_error,
    }


def _write_ask_run_record(
    *,
    run_id: str,
    started_at: float,
    status: str,
    prompt: str,
    answer: str,
    session: Path,
    options: dict,
    summary_result: SummaryCompressionResult | None,
    summary_error: str | None,
    rag_context: str,
    rag_error: str | None,
    indexed_count: int,
    index_error: str | None,
    langsmith_status,
    tool_calls: list[dict],
    error: str | None,
) -> Path:
    record = RunRecord(
        id=run_id,
        timestamp=started_at,
        status=status,  # type: ignore[arg-type]
        prompt=prompt,
        answer=answer,
        session=str(session),
        duration_ms=int((time.time() - started_at) * 1000),
        options=options,
        summary=_summary_result_metadata(summary_result, summary_error),
        rag={
            "enabled": bool(options.get("rag") or options.get("project_rag")),
            "context_loaded": bool(rag_context),
            "context": rag_context,
            "error": rag_error,
        },
        auto_index={
            "enabled": bool(options.get("rag_auto_index")),
            "indexed_count": indexed_count,
            "error": index_error,
        },
        langsmith=_langsmith_metadata(langsmith_status),
        tool_calls=tool_calls,
        error=error,
    )
    return write_run_record(record)


def _print_doctor(check_milvus: bool = False) -> int:
    checks = run_doctor(check_milvus=check_milvus)
    table = Table("status", "check", "detail")
    styles = {"ok": "green", "warn": "yellow", "error": "red"}
    for check in checks:
        table.add_row(f"[{styles[check.status]}]{check.status}[/{styles[check.status]}]", check.name, check.detail)
    console.print(table)
    return doctor_exit_code(checks)


@app.command("doctor")
def doctor_command(
    check_milvus: bool = typer.Option(False, "--check-milvus", help="Try to connect to configured Milvus."),
) -> None:
    """检查本地配置、依赖、session、工具和可选 Milvus 连接。"""
    raise typer.Exit(_print_doctor(check_milvus=check_milvus))


@app.command("status")
def status_command(
    check_milvus: bool = typer.Option(False, "--check-milvus", help="Try to connect to configured Milvus."),
) -> None:
    """`doctor` 的短别名。"""
    raise typer.Exit(_print_doctor(check_milvus=check_milvus))


@app.command("config-show")
def config_show_command(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="Config JSON file."),
    include_missing: bool = typer.Option(False, "--include-missing", help="Show unset keys as null."),
) -> None:
    """查看当前非密钥配置。"""
    try:
        loaded = load_config(config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    console.print(json.dumps(config_to_dict(loaded, include_none=include_missing), ensure_ascii=False, indent=2, sort_keys=True))


@app.command("config-init")
def config_init_command(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="Config JSON file to write."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing config file."),
    model: Optional[str] = typer.Option(None, "--model", help="Default chat model name. API keys still belong in .env."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Default OpenAI-compatible base URL. API keys still belong in .env."),
    memory_limit: int = typer.Option(_default_memory_limit(), "--memory-limit", help="Default short-term memory window size."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Default Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Default Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Default embedding provider."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Default embedding vector dimension."),
    rag_limit: int = typer.Option(_default_rag_limit(), "--rag-limit", help="Default RAG retrieval limit."),
    rag_kind: Optional[str] = typer.Option(_default_rag_kind(), "--rag-kind", help="Default RAG retrieval memory kind."),
    rag_auto_index: bool = typer.Option(_default_rag_auto_index(), "--rag-auto-index/--no-rag-auto-index", help="Default ask auto-index behavior."),
    rag_index_kind: str = typer.Option(_default_rag_index_kind(), "--rag-index-kind", help="Default memory kind for ask auto-index."),
    rag_index_tools: bool = typer.Option(_default_rag_index_tools(), "--rag-index-tools/--no-rag-index-tools", help="Default whether ask auto-index includes tool summaries."),
    rag_dedupe: bool = typer.Option(_default_rag_dedupe(), "--rag-dedupe/--no-rag-dedupe", help="Default RAG dedupe behavior."),
    summary_threshold: int = typer.Option(_default_summary_threshold(), "--summary-threshold", help="Default automatic summary threshold."),
    summary_keep_recent: Optional[int] = typer.Option(_default_summary_keep_recent(), "--summary-keep-recent", help="Default entries to keep out of summary compression."),
    auto_summary: bool = typer.Option(_default_auto_summary(), "--auto-summary/--no-auto-summary", help="Default automatic summary behavior."),
    langsmith_tracing: Optional[bool] = typer.Option(None, "--langsmith-tracing/--no-langsmith-tracing", help="Default LangSmith tracing behavior."),
    langsmith_project: Optional[str] = typer.Option(None, "--langsmith-project", help="Default LangSmith project name."),
    langsmith_endpoint: Optional[str] = typer.Option(None, "--langsmith-endpoint", help="Default LangSmith endpoint."),
    tool_policy: str = typer.Option(_default_tool_policy(), "--tool-policy", help="Default dangerous-tool policy: ask, auto, or deny."),
    tool_write_policy: Optional[str] = typer.Option(_default_tool_write_policy(), "--tool-write-policy", help="Override write tools: ask, auto, or deny."),
    tool_command_policy: Optional[str] = typer.Option(_default_tool_command_policy(), "--tool-command-policy", help="Override command tools: ask, auto, or deny."),
    tool_destructive_policy: Optional[str] = typer.Option(_default_tool_destructive_policy(), "--tool-destructive-policy", help="Override destructive tools: ask, auto, or deny."),
    tool_allow: Optional[str] = typer.Option(_default_tool_allow(), "--tool-allow", help="Comma-separated tools to auto-allow."),
    tool_deny: Optional[str] = typer.Option(_default_tool_deny(), "--tool-deny", help="Comma-separated tools to deny."),
    project_root: str = typer.Option(_default_project_root(), "--project-root", help="Default project root for project indexing."),
    project_include: str = typer.Option(_default_project_include(), "--project-include", help="Comma-separated glob patterns for project indexing."),
    project_exclude: str = typer.Option(_default_project_exclude(), "--project-exclude", help="Comma-separated glob patterns to skip during project indexing."),
    project_rag: bool = typer.Option(_default_project_rag(), "--project-rag/--no-project-rag", help="Default ask project-context retrieval behavior."),
    project_rag_limit: int = typer.Option(_default_project_rag_limit(), "--project-rag-limit", help="Default project-context retrieval limit."),
    mcp_enabled: Optional[bool] = typer.Option(None, "--mcp-enabled/--no-mcp-enabled", help="Default whether ask loads configured MCP tools."),
    skills_dir: str = typer.Option(_default_skills_dir(), "--skills-dir", help="Default directory for Markdown skill files."),
    skills: Optional[str] = typer.Option(_default_skills(), "--skill", help="Comma-separated default skill names to load."),
) -> None:
    """生成非密钥配置文件。"""
    new_config = PiPythonLiteConfig(
        model=model,
        base_url=base_url,
        memory_limit=memory_limit,
        memory_uri=memory_uri,
        memory_collection=memory_collection,
        embedding_provider=embedding_provider,
        embedding_dimension=embedding_dimension,
        rag_limit=rag_limit,
        rag_kind=rag_kind,
        rag_auto_index=rag_auto_index,
        rag_index_kind=rag_index_kind,
        rag_index_tools=rag_index_tools,
        rag_dedupe=rag_dedupe,
        summary_threshold=summary_threshold,
        summary_keep_recent=summary_keep_recent,
        auto_summary=auto_summary,
        langsmith_tracing=langsmith_tracing,
        langsmith_project=langsmith_project,
        langsmith_endpoint=langsmith_endpoint,
        tool_policy=_validate_tool_policy_value("tool_policy", tool_policy),
        tool_write_policy=_validate_tool_policy_value("tool_write_policy", tool_write_policy),
        tool_command_policy=_validate_tool_policy_value("tool_command_policy", tool_command_policy),
        tool_destructive_policy=_validate_tool_policy_value("tool_destructive_policy", tool_destructive_policy),
        tool_allow=_parse_tool_names(tool_allow),
        tool_deny=_parse_tool_names(tool_deny),
        project_root=project_root,
        project_include=parse_pattern_list(project_include, DEFAULT_PROJECT_INCLUDE),
        project_exclude=parse_pattern_list(project_exclude, DEFAULT_PROJECT_EXCLUDE),
        project_rag=project_rag,
        project_rag_limit=project_rag_limit,
        mcp_enabled=mcp_enabled,
        skills_dir=skills_dir,
        skills=_parse_skill_names(skills),
    )
    try:
        path = write_config(new_config, config, overwrite=overwrite)
    except (OSError, FileExistsError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"wrote config to {path}")


@app.command("langsmith-status")
def langsmith_status_command() -> None:
    """查看 LangSmith tracing 是否已配置。"""
    status = configure_langsmith()
    table = Table("item", "value")
    table.add_row("tracing", "on" if status.tracing else "off")
    table.add_row("project", status.project or "-")
    table.add_row("endpoint", status.endpoint or "-")
    table.add_row("api_key", "present" if status.api_key_present else "missing")
    console.print(table)


@app.command("tool-policy")
def tool_policy_command() -> None:
    """查看当前工具权限策略。"""
    console.print(format_tool_policy(policy_from_config(_app_config())))


@app.command()
def ask(
    prompt: str = typer.Argument(..., help="User prompt to send to the agent."),
    session: Path = typer.Option(_default_session_path(), "--session", "-s", help="JSONL session file."),
    debug: bool = typer.Option(False, "--debug", help="Print tool-calling trace."),
    stream: bool = typer.Option(False, "--stream/--no-stream", help="Stream model output locally as it is generated."),
    memory_limit: int = typer.Option(_default_memory_limit(), "--memory-limit", help="Number of recent session messages to send as short-term memory."),
    rag: bool = typer.Option(False, "--rag", help="Load third-layer RAG memory from Milvus."),
    rag_limit: int = typer.Option(_default_rag_limit(), "--rag-limit", help="Maximum number of RAG memory chunks to load."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
    rag_kind: Optional[str] = typer.Option(_default_rag_kind(), "--rag-kind", help="Only retrieve this memory kind: profile/project/document/decision/debug/conversation."),
    project_rag: bool = typer.Option(_default_project_rag(), "--project-rag/--no-project-rag", help="Load project-code context from RAG memory."),
    project_rag_limit: int = typer.Option(_default_project_rag_limit(), "--project-rag-limit", help="Maximum project context chunks to load."),
    rag_auto_index: bool = typer.Option(_default_rag_auto_index(), "--rag-auto-index/--no-rag-auto-index", help="Index this ask turn into Milvus after it finishes."),
    rag_index_kind: str = typer.Option(_default_rag_index_kind(), "--rag-index-kind", help="Memory kind for automatic RAG indexing."),
    rag_dedupe: bool = typer.Option(_default_rag_dedupe(), "--rag-dedupe/--no-rag-dedupe", help="Skip exact duplicate RAG chunks by content hash."),
    rag_index_tools: bool = typer.Option(_default_rag_index_tools(), "--rag-index-tools", help="Include tool call summaries in automatic RAG indexing."),
    rag_index_chunk_size: int = typer.Option(DEFAULT_CHUNK_SIZE, "--rag-index-chunk-size", help="Characters per auto-indexed RAG chunk."),
    rag_index_chunk_overlap: int = typer.Option(DEFAULT_CHUNK_OVERLAP, "--rag-index-chunk-overlap", help="Overlapping characters between auto-indexed chunks."),
    auto_summary: bool = typer.Option(_default_auto_summary(), "--auto-summary/--no-auto-summary", help="Auto-compress old session history into summary memory."),
    summary_threshold: int = typer.Option(_default_summary_threshold(), "--summary-threshold", help="Compress when memory-eligible messages exceed this count."),
    summary_keep_recent: Optional[int] = typer.Option(_default_summary_keep_recent(), "--summary-keep-recent", help="Messages to keep out of summary compression."),
    summary_force: bool = typer.Option(False, "--summary-force", help="Force summary compression even below threshold."),
    tool_policy: str = typer.Option(_default_tool_policy(), "--tool-policy", help="Dangerous-tool policy: ask, auto, or deny."),
    tool_write_policy: Optional[str] = typer.Option(_default_tool_write_policy(), "--tool-write-policy", help="Override write tools: ask, auto, or deny."),
    tool_command_policy: Optional[str] = typer.Option(_default_tool_command_policy(), "--tool-command-policy", help="Override command tools: ask, auto, or deny."),
    tool_destructive_policy: Optional[str] = typer.Option(_default_tool_destructive_policy(), "--tool-destructive-policy", help="Override destructive tools: ask, auto, or deny."),
    tool_allow: Optional[str] = typer.Option(_default_tool_allow(), "--tool-allow", help="Comma-separated tools to auto-allow."),
    tool_deny: Optional[str] = typer.Option(_default_tool_deny(), "--tool-deny", help="Comma-separated tools to deny."),
    mcp: bool = typer.Option(_default_mcp_enabled(), "--mcp/--no-mcp", help="Load configured MCP server tools for this run."),
    skills_dir: str = typer.Option(_default_skills_dir(), "--skills-dir", help="Directory containing Markdown skill files."),
    skills: Optional[str] = typer.Option(_default_skills(), "--skill", help="Comma-separated skill names or skill Markdown paths to load."),
) -> None:
    """向 LangGraph agent 提问一次，类似 pi 的 print mode。"""
    started_at = time.time()
    run_id = new_run_id(started_at)
    selected_tool_policy = _tool_policy_from_options(
        tool_policy=tool_policy,
        tool_write_policy=tool_write_policy,
        tool_command_policy=tool_command_policy,
        tool_destructive_policy=tool_destructive_policy,
        tool_allow=tool_allow,
        tool_deny=tool_deny,
    )
    mcp_tool_count = 0
    mcp_error: str | None = None
    agent_tool_definitions = list(TOOL_DEFINITIONS)
    if mcp:
        try:
            mcp_definitions = load_mcp_tool_definitions(enabled=True)
            agent_tool_definitions.extend(mcp_definitions)
            mcp_tool_count = len(mcp_definitions)
        except (OSError, ValueError, MCPError) as exc:
            mcp_error = f"{type(exc).__name__}: {exc}"
    agent_tools = [definition.to_langchain_tool() for definition in agent_tool_definitions]
    selected_skill_names = _parse_skill_names(skills)
    skills_context = ""
    skills_error: str | None = None
    try:
        loaded_skills = load_selected_skills(selected_skill_names, skills_dir=skills_dir)
        skills_context = format_skills_context(loaded_skills)
    except (OSError, ValueError) as exc:
        loaded_skills = []
        skills_error = f"{type(exc).__name__}: {exc}"

    options = _ask_run_options(
        session=session,
        memory_limit=memory_limit,
        rag=rag,
        rag_limit=rag_limit,
        memory_uri=memory_uri,
        memory_collection=memory_collection,
        embedding_provider=embedding_provider,
        embedding_dimension=embedding_dimension,
        rag_kind=rag_kind,
        project_rag=project_rag,
        project_rag_limit=project_rag_limit,
        rag_auto_index=rag_auto_index,
        rag_index_kind=rag_index_kind,
        rag_dedupe=rag_dedupe,
        rag_index_tools=rag_index_tools,
        rag_index_chunk_size=rag_index_chunk_size,
        rag_index_chunk_overlap=rag_index_chunk_overlap,
        auto_summary=auto_summary,
        summary_threshold=summary_threshold,
        summary_keep_recent=summary_keep_recent,
        summary_force=summary_force,
        tool_policy=selected_tool_policy,
        stream=stream,
        mcp=mcp,
        mcp_tool_count=mcp_tool_count,
        mcp_error=mcp_error,
        skills_dir=skills_dir,
        skills=[skill.name for skill in loaded_skills] if loaded_skills else selected_skill_names,
        skills_error=skills_error,
    )
    langsmith_status = None
    summary_result: SummaryCompressionResult | None = None
    summary_error: str | None = None
    rag_context = ""
    rag_error: str | None = None
    project_context = ""
    project_error: str | None = None
    answer = ""
    tool_summaries: list[dict] = []
    indexed_count = 0
    index_error: str | None = None

    try:
        langsmith_status = configure_langsmith()
        store = JsonlSessionStore(session)
        summary_result, summary_error = _run_summary_compression(
            store,
            enabled=auto_summary,
            threshold=summary_threshold,
            keep_recent=summary_keep_recent if summary_keep_recent is not None else max(memory_limit, 0),
            force=summary_force,
        )
        if summary_error and not debug:
            console.print(f"[yellow]Summary compression unavailable: {summary_error}[/yellow]")
        history_messages = store.to_langchain_messages(limit=memory_limit)
        summary_memory = store.read_summary()
        rag_context, rag_error = _load_rag_context(
            prompt,
            enabled=rag,
            memory_uri=memory_uri,
            collection=memory_collection,
            embedding_provider_name=embedding_provider,
            embedding_dimension=embedding_dimension,
            limit=rag_limit,
            memory_kind=rag_kind,
        )
        project_context, project_error = _load_rag_context(
            prompt,
            enabled=project_rag,
            memory_uri=memory_uri,
            collection=memory_collection,
            embedding_provider_name=embedding_provider,
            embedding_dimension=embedding_dimension,
            limit=project_rag_limit,
            memory_kind="project",
        )
        if rag_error and not debug:
            console.print(f"[yellow]RAG memory unavailable: {rag_error}[/yellow]")
        if project_error and not debug:
            console.print(f"[yellow]Project RAG unavailable: {project_error}[/yellow]")
        if mcp_error and not debug:
            console.print(f"[yellow]MCP tools unavailable: {mcp_error}[/yellow]")
        if skills_error and not debug:
            console.print(f"[yellow]Skills unavailable: {skills_error}[/yellow]")
        combined_rag_context = _join_contexts(rag_context, project_context)
        combined_rag_error = _join_errors(rag_error, project_error)
        store.append("user", prompt)
        if stream and not debug:
            final_trace: AgentTrace | None = None
            for event in run_agent_stream(
                prompt,
                tools=agent_tools,
                tool_definitions=agent_tool_definitions,
                history_messages=history_messages,
                skills_context=skills_context,
                summary_memory=summary_memory,
                rag_memory=combined_rag_context,
                permission_callback=_policy_permission_callback(selected_tool_policy),
            ):
                if event.type == "token":
                    _safe_write_text(event.text)
                elif event.type == "tool_call" and event.tool_call:
                    _safe_write_text(f"\n[tool_call] {event.tool_call.name}\n")
                elif event.type == "tool_result" and event.tool_call:
                    suffix = f" permission={event.tool_call.permission}" if event.tool_call.permission else ""
                    _safe_write_text(f"[tool_result] {event.tool_call.name}{suffix}\n")
                elif event.type == "final":
                    final_trace = event.trace
            _safe_write_text("\n")
            trace = final_trace or AgentTrace(answer="", tool_calls=[])
        else:
            trace = run_agent_with_trace(
                prompt,
                tools=agent_tools,
                tool_definitions=agent_tool_definitions,
                history_messages=history_messages,
                skills_context=skills_context,
                summary_memory=summary_memory,
                rag_memory=combined_rag_context,
                permission_callback=_policy_permission_callback(selected_tool_policy),
            )
        answer = trace.answer
        _append_tool_traces(store, trace.tool_calls)
        tool_summaries = _tool_trace_summaries(trace.tool_calls)

        if debug:
            console.print(Panel(prompt, title="用户输入", border_style="cyan"))
            console.print(Panel(str(len(history_messages)), title="短期记忆消息数", border_style="blue"))
            console.print(Panel(str(bool(summary_memory)), title="摘要记忆已加载", border_style="blue"))
            if summary_result:
                summary_debug = "\n".join(
                    [
                        f"status={summary_result.status}",
                        f"summarized_count={summary_result.summarized_count}",
                        f"kept_recent_count={summary_result.kept_recent_count}",
                        f"last_summarized_entry_id={summary_result.last_summarized_entry_id}",
                        f"reason={summary_result.reason}",
                    ]
                )
                console.print(Panel(summary_debug, title="摘要压缩", border_style="blue"))
            if summary_error:
                console.print(Panel(summary_error, title="摘要压缩错误", border_style="red"))
            console.print(Panel(str(bool(rag_context)), title="RAG 记忆已加载", border_style="blue"))
            console.print(Panel(str(bool(project_context)), title="项目上下文已加载", border_style="blue"))
            console.print(
                Panel(
                    "\n".join(
                        [
                            f"skills_dir={skills_dir}",
                            f"selected={','.join(selected_skill_names) or '-'}",
                            f"loaded={','.join(skill.name for skill in loaded_skills) or '-'}",
                            f"error={skills_error}",
                        ]
                    ),
                    title="Skills",
                    border_style="blue" if not skills_error else "red",
                )
            )
            console.print(
                Panel(
                    "\n".join(
                        [
                            f"enabled={mcp}",
                            f"tool_count={mcp_tool_count}",
                            f"error={mcp_error}",
                        ]
                    ),
                    title="MCP",
                    border_style="blue" if not mcp_error else "red",
                )
            )
            console.print(Panel(format_tool_policy(selected_tool_policy), title="工具权限策略", border_style="blue"))
            console.print(
                Panel(
                    "\n".join(
                        [
                            f"tracing={langsmith_status.tracing}",
                            f"project={langsmith_status.project}",
                            f"endpoint={langsmith_status.endpoint}",
                            f"api_key_present={langsmith_status.api_key_present}",
                        ]
                    ),
                    title="LangSmith",
                    border_style="blue" if langsmith_status.tracing else "yellow",
                )
            )
            if rag_error:
                console.print(Panel(rag_error, title="RAG 记忆错误", border_style="red"))
            if project_error:
                console.print(Panel(project_error, title="项目上下文错误", border_style="red"))
            for index, tool_call in enumerate(trace.tool_calls, start=1):
                args = _format_tool_args(tool_call.args)
                title = f"工具调用 {index}: {tool_call.name}"
                if tool_call.permission:
                    title += f" / permission={tool_call.permission}"
                console.print(Panel(args, title=title, border_style="yellow"))
                console.print(Panel(tool_call.result, title=f"工具结果 {index}: {tool_call.name}", border_style="green"))
            console.print(Panel(answer, title="最终回答", border_style="magenta"))

        store.append(
            "assistant",
            answer,
            tool_call_count=len(trace.tool_calls),
            tool_calls=tool_summaries,
        )
        indexed_count, index_error = _index_rag_turn_memory(
            enabled=rag_auto_index,
            prompt=prompt,
            answer=answer,
            session=session,
            tool_calls=tool_summaries,
            include_tools=rag_index_tools,
            memory_uri=memory_uri,
            collection=memory_collection,
            embedding_provider_name=embedding_provider,
            embedding_dimension=embedding_dimension,
            chunk_size=rag_index_chunk_size,
            chunk_overlap=rag_index_chunk_overlap,
            memory_kind=rag_index_kind,
            dedupe=rag_dedupe,
        )
        if debug and rag_auto_index:
            index_debug = "\n".join(
                [
                    f"indexed_count={indexed_count}",
                    f"include_tools={rag_index_tools}",
                    f"memory_kind={rag_index_kind}",
                    f"dedupe={rag_dedupe}",
                    f"collection={memory_collection}",
                    f"memory_uri={memory_uri}",
                    f"error={index_error}",
                ]
            )
            console.print(Panel(index_debug, title="RAG 自动入库", border_style="blue" if not index_error else "red"))
        if index_error and not debug:
            console.print(f"[yellow]RAG auto-index unavailable: {index_error}[/yellow]")
        run_path = _write_ask_run_record(
            run_id=run_id,
            started_at=started_at,
            status="success",
            prompt=prompt,
            answer=answer,
            session=session,
            options=options,
            summary_result=summary_result,
            summary_error=summary_error,
            rag_context=combined_rag_context,
            rag_error=combined_rag_error,
            indexed_count=indexed_count,
            index_error=index_error,
            langsmith_status=langsmith_status,
            tool_calls=tool_summaries,
            error=None,
        )
        if debug:
            console.print(Panel(str(run_path), title="Run History", border_style="blue"))
        if not debug and not stream:
            console.print(answer)
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        _write_ask_run_record(
            run_id=run_id,
            started_at=started_at,
            status="error",
            prompt=prompt,
            answer=answer,
            session=session,
            options=options,
            summary_result=summary_result,
            summary_error=summary_error,
            rag_context=_join_contexts(rag_context, project_context),
            rag_error=_join_errors(rag_error, project_error),
            indexed_count=indexed_count,
            index_error=index_error,
            langsmith_status=langsmith_status,
            tool_calls=tool_summaries,
            error=error_text,
        )
        raise


@app.command("run-list")
def run_list_command(
    runs_dir: Path = typer.Option(DEFAULT_RUNS_DIR, "--dir", help="Directory containing run JSON records."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Show only the newest N runs."),
) -> None:
    """列出本地 ask 运行记录。"""
    runs = list_run_records(runs_dir)
    if limit is not None and limit > 0:
        runs = runs[:limit]
    if not runs:
        console.print("(no run records)")
        return

    table = Table("run", "status", "duration_ms", "tools", "session", "prompt")
    styles = {"success": "green", "error": "red"}
    for info in runs:
        table.add_row(
            info.id,
            f"[{styles.get(info.status, 'white')}]{info.status}[/{styles.get(info.status, 'white')}]",
            str(info.duration_ms),
            str(info.tool_call_count),
            info.session,
            info.prompt_preview,
        )
    console.print(table)


@app.command("run-show")
def run_show_command(
    run: str = typer.Argument(..., help="Run id or JSON file path."),
    runs_dir: Path = typer.Option(DEFAULT_RUNS_DIR, "--dir", help="Directory containing run JSON records."),
    max_chars: int = typer.Option(2000, "--max-chars", help="Maximum prompt/answer characters to print."),
) -> None:
    """查看一条本地 ask 运行记录。"""
    try:
        record = read_run_record(run, runs_dir)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    _safe_print_text(format_run_record(record, max_chars=max_chars))


def _replay_option(record: RunRecord, name: str, default):
    return record.options.get(name, default)


def _replay_tool_list_option(record: RunRecord, name: str, default: Optional[str]) -> Optional[str]:
    value = record.options.get(name)
    if isinstance(value, list):
        return ",".join(str(item) for item in value if str(item).strip()) or None
    if value is None:
        return default
    return str(value)


def _format_replay_preview(record: RunRecord, replay_session: Path | None) -> str:
    options = record.options
    selected_session = replay_session or Path(str(options.get("session") or record.session))
    preview = {
        "prompt": record.prompt,
        "session": str(selected_session),
        "memory_limit": options.get("memory_limit"),
        "rag": options.get("rag"),
        "project_rag": options.get("project_rag"),
        "project_rag_limit": options.get("project_rag_limit"),
        "rag_auto_index": options.get("rag_auto_index"),
        "auto_summary": options.get("auto_summary"),
        "summary_force": options.get("summary_force"),
        "model": options.get("model"),
        "base_url": options.get("base_url"),
        "tool_policy": options.get("tool_policy"),
        "tool_write_policy": options.get("tool_write_policy"),
        "tool_command_policy": options.get("tool_command_policy"),
        "tool_destructive_policy": options.get("tool_destructive_policy"),
        "tool_allow": options.get("tool_allow"),
        "tool_deny": options.get("tool_deny"),
        "mcp": options.get("mcp"),
        "mcp_tool_count": options.get("mcp_tool_count"),
        "skills_dir": options.get("skills_dir"),
        "skills": options.get("skills"),
    }
    return json.dumps(preview, ensure_ascii=False, indent=2, sort_keys=True)


@app.command("run-replay")
def run_replay_command(
    run: str = typer.Argument(..., help="Run id or JSON file path to replay."),
    runs_dir: Path = typer.Option(DEFAULT_RUNS_DIR, "--dir", help="Directory containing run JSON records."),
    replay_session: Optional[Path] = typer.Option(None, "--session", "-s", help="Override the recorded session path for the replay."),
    debug: bool = typer.Option(False, "--debug", help="Replay with ask debug output."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print replay settings without calling the model."),
) -> None:
    """按原始 prompt 和主要选项重放一次 ask。"""
    try:
        record = read_run_record(run, runs_dir)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    if dry_run:
        console.print(_format_replay_preview(record, replay_session))
        return

    selected_session = replay_session or Path(str(_replay_option(record, "session", record.session)))
    ask(
        record.prompt,
        session=selected_session,
        debug=debug,
        memory_limit=int(_replay_option(record, "memory_limit", _default_memory_limit())),
        rag=bool(_replay_option(record, "rag", False)),
        rag_limit=int(_replay_option(record, "rag_limit", _default_rag_limit())),
        memory_uri=str(_replay_option(record, "memory_uri", _default_memory_uri())),
        memory_collection=str(_replay_option(record, "memory_collection", _default_memory_collection())),
        embedding_provider=str(_replay_option(record, "embedding_provider", _default_embedding_provider())),
        embedding_dimension=_replay_option(record, "embedding_dimension", _default_embedding_dimension()),
        rag_kind=_replay_option(record, "rag_kind", _default_rag_kind()),
        project_rag=bool(_replay_option(record, "project_rag", _default_project_rag())),
        project_rag_limit=int(_replay_option(record, "project_rag_limit", _default_project_rag_limit())),
        rag_auto_index=bool(_replay_option(record, "rag_auto_index", _default_rag_auto_index())),
        rag_index_kind=str(_replay_option(record, "rag_index_kind", _default_rag_index_kind())),
        rag_dedupe=bool(_replay_option(record, "rag_dedupe", _default_rag_dedupe())),
        rag_index_tools=bool(_replay_option(record, "rag_index_tools", _default_rag_index_tools())),
        rag_index_chunk_size=int(_replay_option(record, "rag_index_chunk_size", DEFAULT_CHUNK_SIZE)),
        rag_index_chunk_overlap=int(_replay_option(record, "rag_index_chunk_overlap", DEFAULT_CHUNK_OVERLAP)),
        auto_summary=bool(_replay_option(record, "auto_summary", _default_auto_summary())),
        summary_threshold=int(_replay_option(record, "summary_threshold", _default_summary_threshold())),
        summary_keep_recent=_replay_option(record, "summary_keep_recent", _default_summary_keep_recent()),
        summary_force=bool(_replay_option(record, "summary_force", False)),
        tool_policy=str(_replay_option(record, "tool_policy", _default_tool_policy())),
        tool_write_policy=_replay_option(record, "tool_write_policy", _default_tool_write_policy()),
        tool_command_policy=_replay_option(record, "tool_command_policy", _default_tool_command_policy()),
        tool_destructive_policy=_replay_option(record, "tool_destructive_policy", _default_tool_destructive_policy()),
        tool_allow=_replay_tool_list_option(record, "tool_allow", _default_tool_allow()),
        tool_deny=_replay_tool_list_option(record, "tool_deny", _default_tool_deny()),
        mcp=bool(_replay_option(record, "mcp", _default_mcp_enabled())),
        skills_dir=str(_replay_option(record, "skills_dir", _default_skills_dir())),
        skills=_replay_tool_list_option(record, "skills", _default_skills()),
    )


@app.command("read")
def read_command(
    path: str,
    offset: int = typer.Option(1, help="1-based starting line."),
    limit: Optional[int] = typer.Option(None, help="Maximum number of lines to read."),
) -> None:
    """通过 agent tool 共用的函数读取文件。"""
    console.print(read_file(path=path, offset=offset, limit=limit))


@app.command("write")
def write_command(path: str, content: str) -> None:
    """通过 agent tool 共用的函数写入文件。"""
    console.print(write_file(path=path, content=content))


@app.command("edit")
def edit_command(path: str, old_text: str, new_text: str) -> None:
    """通过 agent tool 共用的函数编辑文件。"""
    console.print(edit_file(path=path, old_text=old_text, new_text=new_text))


@app.command("bash")
def bash_command(command: str, timeout: int = typer.Option(30, help="Timeout in seconds.")) -> None:
    """通过 agent tool 共用的函数执行命令。"""
    console.print(run_bash(command=command, timeout=timeout))


@app.command("list")
def list_command(
    path: str = typer.Argument(".", help="Directory to list."),
    limit: int = typer.Option(200, help="Maximum number of entries."),
) -> None:
    """通过 agent tool 共用的函数列出目录。"""
    console.print(list_files(path=path, limit=limit))


@app.command("find")
def find_command(
    pattern: str,
    path: str = typer.Option(".", help="Directory to search in."),
    limit: int = typer.Option(200, help="Maximum number of matches."),
) -> None:
    """通过 agent tool 共用的函数查找文件。"""
    console.print(find_files(pattern=pattern, path=path, limit=limit))


@app.command("grep")
def grep_command(
    pattern: str,
    path: str = typer.Option(".", help="File or directory to search in."),
    limit: int = typer.Option(100, help="Maximum number of matches."),
) -> None:
    """通过 agent tool 共用的函数搜索文本。"""
    console.print(grep_text(pattern=pattern, path=path, limit=limit))


@app.command("weather")
def weather_command(location: str) -> None:
    """通过 agent tool 共用的函数查询天气。"""
    console.print(get_weather(location=location))


@app.command("session-list")
def session_list_command(
    sessions_dir: Path = typer.Option(Path(".pi-python-lite") / "sessions", "--dir", help="Directory containing JSONL session files."),
) -> None:
    """列出本地 JSONL session 文件。"""
    paths = list_session_files(sessions_dir)
    if not paths:
        console.print("(no sessions)")
        return

    active = get_active_session_path(sessions_dir)
    table = Table("active", "session", "entries", "roles", "summary", "latest")
    for path in paths:
        info = inspect_session_file(path)
        roles = ", ".join(f"{role}:{count}" for role, count in sorted(info.role_counts.items())) or "-"
        summary = "yes" if info.summary_exists else "no"
        latest = f"{info.latest_role}: {info.latest_preview}" if info.latest_role else "-"
        marker = "*" if info.path == active else ""
        table.add_row(marker, str(info.path), str(info.entry_count), roles, summary, latest)
    console.print(table)


@app.command("session-copy")
def session_copy_command(
    source: Path = typer.Argument(..., help="Source JSONL session file."),
    target: Path = typer.Argument(..., help="Target JSONL session file."),
    summary: bool = typer.Option(True, "--summary/--no-summary", help="Copy the .summary.md sidecar file when it exists."),
    summary_state: bool = typer.Option(True, "--summary-state/--no-summary-state", help="Copy the .summary.state.json sidecar file when it exists."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite target files if they already exist."),
) -> None:
    """复制一个 JSONL session。"""
    try:
        copied = copy_session(
            source,
            target,
            include_summary=summary,
            include_summary_state=summary_state,
            overwrite=overwrite,
        )
    except (FileNotFoundError, IsADirectoryError, FileExistsError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"copied session to {copied}")


@app.command("session-fork")
def session_fork_command(
    source: Path = typer.Argument(..., help="Source JSONL session file."),
    target: Path = typer.Argument(..., help="Target JSONL session file."),
    entry_id: Optional[str] = typer.Option(None, "--entry-id", help="Fork at this entry id."),
    entry_index: Optional[int] = typer.Option(None, "--entry-index", help="Fork at this 1-based entry index."),
    position: str = typer.Option("at", "--position", help="Fork position: at or before."),
    summary: bool = typer.Option(False, "--summary/--no-summary", help="Copy the .summary.md sidecar file. Defaults off to avoid future-context leakage."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite target files if they already exist."),
) -> None:
    """从一个 JSONL session 分叉出新 session。"""
    if position not in {"at", "before"}:
        raise typer.BadParameter("position must be 'at' or 'before'")
    try:
        forked = fork_session(
            source,
            target,
            entry_id=entry_id,
            entry_index=entry_index,
            position=position,  # type: ignore[arg-type]
            include_summary=summary,
            overwrite=overwrite,
        )
    except (FileNotFoundError, IsADirectoryError, FileExistsError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"forked session to {forked}")


@app.command("session-resume")
def session_resume_command(
    session: Path = typer.Argument(..., help="JSONL session file to use as the default session."),
    sessions_dir: Path = typer.Option(Path(".pi-python-lite") / "sessions", "--dir", help="Directory that stores the current-session pointer."),
) -> None:
    """设置后续默认使用的 JSONL session。"""
    try:
        active = set_active_session_path(session, sessions_dir)
    except (FileNotFoundError, IsADirectoryError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"active session set to {active}")


@app.command("session-show")
def session_show_command(
    session: Path = typer.Option(_default_session_path(), "--session", "-s", help="JSONL session file."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Show only the latest N matching entries."),
    role: Optional[str] = typer.Option(None, "--role", help="Only show one role: user/assistant/tool/system."),
    max_chars: int = typer.Option(1000, "--max-chars", help="Maximum content characters per entry."),
    metadata: bool = typer.Option(True, "--metadata/--no-metadata", help="Show entry metadata."),
) -> None:
    """查看本地 JSONL session 内容。"""
    if role is not None and role not in {"user", "assistant", "tool", "system"}:
        raise typer.BadParameter("role must be one of: user, assistant, tool, system")

    store = JsonlSessionStore(session)
    entries = filter_session_entries(store.read_entries(), role=role, limit=limit)  # type: ignore[arg-type]
    if not entries:
        console.print("(no session entries)")
        return

    for index, entry in enumerate(entries, start=1):
        console.print(
            Panel(
                format_session_entry(entry, index=index, max_chars=max_chars, include_metadata=metadata),
                border_style="blue",
            )
        )


@app.command("session-export")
def session_export_command(
    session: Path = typer.Option(_default_session_path(), "--session", "-s", help="JSONL session file."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Markdown output file. Defaults to the session path with .md suffix."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Export only the latest N matching entries."),
    role: Optional[str] = typer.Option(None, "--role", help="Only export one role: user/assistant/tool/system."),
    summary: bool = typer.Option(True, "--summary/--no-summary", help="Include summary memory when it exists."),
    metadata: bool = typer.Option(True, "--metadata/--no-metadata", help="Include entry metadata."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite output file if it already exists."),
) -> None:
    """把 JSONL session 导出为 Markdown。"""
    if role is not None and role not in {"user", "assistant", "tool", "system"}:
        raise typer.BadParameter("role must be one of: user, assistant, tool, system")

    target = output or session.with_suffix(".md")
    try:
        exported = export_session_to_markdown(
            session,
            target,
            role=role,  # type: ignore[arg-type]
            limit=limit,
            include_summary=summary,
            include_metadata=metadata,
            overwrite=overwrite,
        )
    except (FileNotFoundError, FileExistsError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"exported session to {exported}")


@app.command("summary-show")
def summary_show_command(
    session: Path = typer.Option(_default_session_path(), "--session", "-s", help="JSONL session file."),
) -> None:
    """查看当前 session 的摘要记忆。"""
    summary = JsonlSessionStore(session).read_summary()
    console.print(summary or "(empty summary)")


@app.command("summary-write")
def summary_write_command(
    content: str = typer.Argument(..., help="Summary memory content."),
    session: Path = typer.Option(_default_session_path(), "--session", "-s", help="JSONL session file."),
) -> None:
    """写入或覆盖当前 session 的摘要记忆。"""
    store = JsonlSessionStore(session)
    store.write_summary(content)
    console.print(f"wrote summary memory to {store.summary_path}")


@app.command("summary-auto")
def summary_auto_command(
    session: Path = typer.Option(_default_session_path(), "--session", "-s", help="JSONL session file."),
    threshold: int = typer.Option(_default_summary_threshold(), "--threshold", help="Compress when memory-eligible messages exceed this count."),
    keep_recent: int = typer.Option(_default_summary_keep_recent() or DEFAULT_SUMMARY_KEEP_RECENT, "--keep-recent", help="Messages to keep out of summary compression."),
    force: bool = typer.Option(False, "--force", help="Force compression even below threshold."),
) -> None:
    """自动压缩短期窗口外的旧历史到摘要记忆。"""
    store = JsonlSessionStore(session)
    result = compress_summary_if_needed(
        store,
        threshold=threshold,
        keep_recent=keep_recent,
        force=force,
    )
    console.print(
        "\n".join(
            [
                f"status={result.status}",
                f"summarized_count={result.summarized_count}",
                f"kept_recent_count={result.kept_recent_count}",
                f"summary_path={store.summary_path}",
                f"last_summarized_entry_id={result.last_summarized_entry_id}",
                f"reason={result.reason}",
            ]
        )
    )


@app.command("memory-add")
def memory_add_command(
    content: str = typer.Argument(..., help="Text to add to long-term RAG memory."),
    source: str = typer.Option("manual", "--source", help="Memory source label."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
    memory_kind: str = typer.Option(_default_rag_index_kind(), "--memory-kind", help="Memory kind: profile/project/document/decision/debug/conversation."),
    dedupe: bool = typer.Option(True, "--dedupe/--no-dedupe", help="Skip exact duplicate chunks by content hash."),
    chunk_size: int = typer.Option(DEFAULT_CHUNK_SIZE, "--chunk-size", help="Characters per RAG chunk."),
    chunk_overlap: int = typer.Option(DEFAULT_CHUNK_OVERLAP, "--chunk-overlap", help="Overlapping characters between chunks."),
) -> None:
    """手动写入第三层 RAG 长期记忆。"""
    provider = create_embedding_provider(embedding_provider, dimension=embedding_dimension)
    store = MilvusMemoryStore(memory_uri, collection_name=memory_collection, dimension=provider.dimension)
    documents = build_memory_documents(
        content,
        source=source,
        memory_kind=normalize_memory_kind(memory_kind),
        chunk_size=chunk_size,
        overlap=chunk_overlap,
    )
    count = store.add_documents(documents, provider, dedupe=dedupe)
    console.print(f"indexed {count} memory chunk(s) into {memory_collection}")


@app.command("memory-index-session")
def memory_index_session_command(
    session: Path = typer.Option(_default_session_path(), "--session", "-s", help="JSONL session file."),
    include_tools: bool = typer.Option(False, "--include-tools", help="Include tool logs in RAG indexing."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
    memory_kind: str = typer.Option(_default_rag_index_kind(), "--memory-kind", help="Memory kind: profile/project/document/decision/debug/conversation."),
    dedupe: bool = typer.Option(True, "--dedupe/--no-dedupe", help="Skip exact duplicate chunks by content hash."),
    chunk_size: int = typer.Option(DEFAULT_CHUNK_SIZE, "--chunk-size", help="Characters per RAG chunk."),
    chunk_overlap: int = typer.Option(DEFAULT_CHUNK_OVERLAP, "--chunk-overlap", help="Overlapping characters between chunks."),
) -> None:
    """把当前 JSONL session 切块后写入第三层 RAG 长期记忆。"""
    store = JsonlSessionStore(session)
    provider = create_embedding_provider(embedding_provider, dimension=embedding_dimension)
    memory_store = MilvusMemoryStore(memory_uri, collection_name=memory_collection, dimension=provider.dimension)
    documents = build_session_memory_documents(
        store.read_entries(),
        source=str(session),
        include_tools=include_tools,
        memory_kind=normalize_memory_kind(memory_kind),
        chunk_size=chunk_size,
        overlap=chunk_overlap,
    )
    count = memory_store.add_documents(documents, provider, dedupe=dedupe)
    console.print(f"indexed {count} session memory chunk(s) into {memory_collection}")


@app.command("memory-search")
def memory_search_command(
    query: str = typer.Argument(..., help="Query long-term RAG memory."),
    limit: int = typer.Option(_default_rag_limit(), "--limit", help="Maximum number of results."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
    memory_kind: Optional[str] = typer.Option(_default_rag_kind(), "--memory-kind", help="Only search this memory kind."),
) -> None:
    """查询第三层 RAG 长期记忆。"""
    provider = create_embedding_provider(embedding_provider, dimension=embedding_dimension)
    store = MilvusMemoryStore(memory_uri, collection_name=memory_collection, dimension=provider.dimension)
    selected_kind = normalize_memory_kind(memory_kind) if memory_kind else None
    results = store.search(query, embedding_provider=provider, limit=limit, memory_kind=selected_kind)
    console.print(format_rag_context(results) or "(no memory results)")


@app.command("project-index")
def project_index_command(
    root: str = typer.Option(_default_project_root(), "--root", help="Project root to index."),
    include: str = typer.Option(_default_project_include(), "--include", help="Comma-separated glob patterns to index."),
    exclude: str = typer.Option(_default_project_exclude(), "--exclude", help="Comma-separated glob patterns to skip."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
    dedupe: bool = typer.Option(_default_rag_dedupe(), "--dedupe/--no-dedupe", help="Skip exact duplicate chunks by content hash."),
    chunk_size: int = typer.Option(DEFAULT_CHUNK_SIZE, "--chunk-size", help="Characters per project chunk."),
    chunk_overlap: int = typer.Option(DEFAULT_CHUNK_OVERLAP, "--chunk-overlap", help="Overlapping characters between chunks."),
    max_file_chars: int = typer.Option(DEFAULT_PROJECT_MAX_FILE_CHARS, "--max-file-chars", help="Maximum characters to read from one file."),
    dry_run: bool = typer.Option(False, "--dry-run", help="List discovered files without writing to Milvus."),
) -> None:
    """把当前项目源码/文档切块后写入 project RAG 记忆。"""
    include_patterns = parse_pattern_list(include, DEFAULT_PROJECT_INCLUDE)
    exclude_patterns = parse_pattern_list(exclude, DEFAULT_PROJECT_EXCLUDE)
    files = discover_project_files(root, include_patterns=include_patterns, exclude_patterns=exclude_patterns)
    if dry_run:
        for project_file in files:
            console.print(project_file.relative_path)
        console.print(f"discovered {len(files)} project file(s)")
        return

    provider = create_embedding_provider(embedding_provider, dimension=embedding_dimension)
    store = MilvusMemoryStore(memory_uri, collection_name=memory_collection, dimension=provider.dimension)
    documents = build_project_memory_documents(
        root,
        include_patterns=include_patterns,
        exclude_patterns=exclude_patterns,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
        max_file_chars=max_file_chars,
    )
    count = store.add_documents(documents, provider, dedupe=dedupe)
    console.print(f"indexed {count} project chunk(s) from {len(files)} file(s) into {memory_collection}")


@app.command("project-search")
def project_search_command(
    query: str = typer.Argument(..., help="Query project RAG context."),
    limit: int = typer.Option(_default_project_rag_limit(), "--limit", help="Maximum number of project chunks to return."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
) -> None:
    """查询 project RAG 记忆。"""
    provider = create_embedding_provider(embedding_provider, dimension=embedding_dimension)
    store = MilvusMemoryStore(memory_uri, collection_name=memory_collection, dimension=provider.dimension)
    results = store.search(query, embedding_provider=provider, limit=limit, memory_kind="project")
    console.print(format_rag_context(results) or "(no project results)")


@app.command("doc-index")
def doc_index_command(
    path: Path = typer.Argument(..., help="Document file or directory to index."),
    parser: str = typer.Option("auto", "--parser", help="Parser backend: auto, text, pypdf, pdfplumber, mineru, or marker."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
    dedupe: bool = typer.Option(_default_rag_dedupe(), "--dedupe/--no-dedupe", help="Skip exact duplicate chunks by content hash."),
    chunk_size: int = typer.Option(DEFAULT_CHUNK_SIZE, "--chunk-size", help="Characters per document chunk."),
    chunk_overlap: int = typer.Option(DEFAULT_CHUNK_OVERLAP, "--chunk-overlap", help="Overlapping characters between chunks."),
    max_chars: int = typer.Option(DEFAULT_DOCUMENT_MAX_CHARS, "--max-chars", help="Maximum extracted characters per document."),
    dry_run: bool = typer.Option(False, "--dry-run", help="List discovered documents without writing to Milvus."),
) -> None:
    """把 PDF/Markdown/文本文档切块后写入 document RAG 记忆。"""
    files = discover_document_files(path)
    if dry_run:
        for document_file in files:
            console.print(document_file)
        console.print(f"discovered {len(files)} document file(s)")
        return

    try:
        documents = build_document_memory_documents(
            path,
            parser=parser,  # type: ignore[arg-type]
            chunk_size=chunk_size,
            overlap=chunk_overlap,
            max_chars=max_chars,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    provider = create_embedding_provider(embedding_provider, dimension=embedding_dimension)
    store = MilvusMemoryStore(memory_uri, collection_name=memory_collection, dimension=provider.dimension)
    count = store.add_documents(documents, provider, dedupe=dedupe)
    console.print(f"indexed {count} document chunk(s) from {len(files)} file(s) into {memory_collection}")


@app.command("doc-search")
def doc_search_command(
    query: str = typer.Argument(..., help="Query indexed document RAG context."),
    limit: int = typer.Option(_default_rag_limit(), "--limit", help="Maximum number of document chunks to return."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
) -> None:
    """查询 document RAG 记忆。"""
    provider = create_embedding_provider(embedding_provider, dimension=embedding_dimension)
    store = MilvusMemoryStore(memory_uri, collection_name=memory_collection, dimension=provider.dimension)
    results = store.search(query, embedding_provider=provider, limit=limit, memory_kind="document")
    console.print(format_rag_context(results) or "(no document results)")


def _chat_help_text() -> str:
    return "\n".join(
        [
            "Commands:",
            "/help                         show this help",
            "/exit, exit                   leave chat",
            "/quit, quit                   leave chat",
            "/session                      show active session summary",
            "/runs                         show recent run history",
            "/policy                       show active tool policy",
            "/project-search <query>       search indexed project context",
            "/project-index [--dry-run]    index project context",
            "/doc-search <query>           search indexed documents",
            "/doc-index <path>             index PDF/Markdown/text documents",
        ]
    )


def _latest_run_id_after(started_at: float, runs_dir: Path = DEFAULT_RUNS_DIR) -> str | None:
    for info in list_run_records(runs_dir):
        if info.timestamp >= started_at:
            return info.id
    return None


def _print_chat_session(session: Path) -> None:
    info = inspect_session_file(session)
    roles = ", ".join(f"{role}:{count}" for role, count in sorted(info.role_counts.items())) or "-"
    detail = "\n".join(
        [
            f"path={info.path}",
            f"entries={info.entry_count}",
            f"roles={roles}",
            f"summary={'yes' if info.summary_exists else 'no'}",
        ]
    )
    console.print(Panel(detail, title="Session", border_style="blue"))


def _print_chat_runs(limit: int = 5) -> None:
    runs = list_run_records(DEFAULT_RUNS_DIR)[:limit]
    if not runs:
        console.print("(no run records)")
        return
    table = Table("run", "status", "ms", "tools", "prompt")
    for info in runs:
        table.add_row(info.id, info.status, str(info.duration_ms), str(info.tool_call_count), info.prompt_preview)
    console.print(table)


@app.command("chat")
def chat_command(
    session: Path = typer.Option(_default_session_path(), "--session", "-s", help="JSONL session file."),
    debug: bool = typer.Option(False, "--debug", help="Print each ask turn with debug panels."),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream model output for each chat turn."),
    memory_limit: int = typer.Option(_default_memory_limit(), "--memory-limit", help="Number of recent session messages to send as short-term memory."),
    rag: bool = typer.Option(False, "--rag", help="Load third-layer RAG memory from Milvus."),
    rag_limit: int = typer.Option(_default_rag_limit(), "--rag-limit", help="Maximum number of RAG memory chunks to load."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
    rag_kind: Optional[str] = typer.Option(_default_rag_kind(), "--rag-kind", help="Only retrieve this memory kind."),
    project_rag: bool = typer.Option(_default_project_rag(), "--project-rag/--no-project-rag", help="Load project-code context from RAG memory."),
    project_rag_limit: int = typer.Option(_default_project_rag_limit(), "--project-rag-limit", help="Maximum project context chunks to load."),
    rag_auto_index: bool = typer.Option(_default_rag_auto_index(), "--rag-auto-index/--no-rag-auto-index", help="Index each chat turn into Milvus after it finishes."),
    rag_index_kind: str = typer.Option(_default_rag_index_kind(), "--rag-index-kind", help="Memory kind for automatic RAG indexing."),
    rag_dedupe: bool = typer.Option(_default_rag_dedupe(), "--rag-dedupe/--no-rag-dedupe", help="Skip exact duplicate RAG chunks by content hash."),
    rag_index_tools: bool = typer.Option(_default_rag_index_tools(), "--rag-index-tools", help="Include tool call summaries in automatic RAG indexing."),
    auto_summary: bool = typer.Option(_default_auto_summary(), "--auto-summary/--no-auto-summary", help="Auto-compress old session history into summary memory."),
    summary_threshold: int = typer.Option(_default_summary_threshold(), "--summary-threshold", help="Compress when memory-eligible messages exceed this count."),
    summary_keep_recent: Optional[int] = typer.Option(_default_summary_keep_recent(), "--summary-keep-recent", help="Messages to keep out of summary compression."),
    tool_policy: str = typer.Option(_default_tool_policy(), "--tool-policy", help="Dangerous-tool policy: ask, auto, or deny."),
    tool_write_policy: Optional[str] = typer.Option(_default_tool_write_policy(), "--tool-write-policy", help="Override write tools: ask, auto, or deny."),
    tool_command_policy: Optional[str] = typer.Option(_default_tool_command_policy(), "--tool-command-policy", help="Override command tools: ask, auto, or deny."),
    tool_destructive_policy: Optional[str] = typer.Option(_default_tool_destructive_policy(), "--tool-destructive-policy", help="Override destructive tools: ask, auto, or deny."),
    tool_allow: Optional[str] = typer.Option(_default_tool_allow(), "--tool-allow", help="Comma-separated tools to auto-allow."),
    tool_deny: Optional[str] = typer.Option(_default_tool_deny(), "--tool-deny", help="Comma-separated tools to deny."),
    mcp: bool = typer.Option(_default_mcp_enabled(), "--mcp/--no-mcp", help="Load configured MCP server tools for each chat turn."),
    skills_dir: str = typer.Option(_default_skills_dir(), "--skills-dir", help="Directory containing Markdown skill files."),
    skills: Optional[str] = typer.Option(_default_skills(), "--skill", help="Comma-separated skill names or skill Markdown paths to load."),
) -> None:
    """启动 Rich + prompt_toolkit 终端连续对话模式。"""
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory
    except ImportError as exc:
        console.print("[red]prompt_toolkit is not installed. Run: pip install -e .[/red]")
        raise typer.Exit(1) from exc

    history_path = Path(".pi-python-lite") / "chat_history.txt"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        prompt_session = PromptSession(history=FileHistory(str(history_path)))
    except Exception:
        prompt_session = None
    selected_tool_policy = _tool_policy_from_options(
        tool_policy=tool_policy,
        tool_write_policy=tool_write_policy,
        tool_command_policy=tool_command_policy,
        tool_destructive_policy=tool_destructive_policy,
        tool_allow=tool_allow,
        tool_deny=tool_deny,
    )

    console.rule("[bold cyan]pi-python-lite chat[/bold cyan]")
    console.print(
        Panel(
            "\n".join(
                [
                    f"session={session}",
                    f"project_rag={project_rag}",
                    f"rag={rag}",
                    f"stream={stream and not debug}",
                    f"mcp={mcp}",
                    f"skills={skills or '-'}",
                    f"memory_uri={memory_uri}",
                    f"tool_policy={selected_tool_policy.default}",
                    "type /help for commands, /exit to leave",
                ]
            ),
            title="Chat Ready",
            border_style="cyan",
        )
    )

    while True:
        try:
            raw = (prompt_session.prompt("pi> ") if prompt_session else input("pi> ")).strip()
        except KeyboardInterrupt:
            console.print("[yellow]Use /exit to leave chat.[/yellow]")
            continue
        except EOFError:
            console.print()
            break

        if not raw:
            continue
        command, _, rest = raw.partition(" ")
        normalized = command.lower()
        if normalized in {"/exit", "/quit", "exit", "quit"}:
            break
        if normalized == "/help":
            console.print(Panel(_chat_help_text(), title="Help", border_style="blue"))
            continue
        if normalized == "/session":
            _print_chat_session(session)
            continue
        if normalized == "/runs":
            _print_chat_runs()
            continue
        if normalized == "/policy":
            console.print(Panel(format_tool_policy(selected_tool_policy), title="Tool Policy", border_style="blue"))
            continue
        if normalized == "/project-search":
            query = rest.strip()
            if not query:
                console.print("[yellow]Usage: /project-search <query>[/yellow]")
                continue
            project_search_command(
                query,
                limit=project_rag_limit,
                memory_uri=memory_uri,
                memory_collection=memory_collection,
                embedding_provider=embedding_provider,
                embedding_dimension=embedding_dimension,
            )
            continue
        if normalized == "/project-index":
            dry_run = "--dry-run" in rest
            project_index_command(
                root=_default_project_root(),
                include=_default_project_include(),
                exclude=_default_project_exclude(),
                memory_uri=memory_uri,
                memory_collection=memory_collection,
                embedding_provider=embedding_provider,
                embedding_dimension=embedding_dimension,
                dedupe=rag_dedupe,
                chunk_size=DEFAULT_CHUNK_SIZE,
                chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                max_file_chars=DEFAULT_PROJECT_MAX_FILE_CHARS,
                dry_run=dry_run,
            )
            continue
        if normalized == "/doc-search":
            query = rest.strip()
            if not query:
                console.print("[yellow]Usage: /doc-search <query>[/yellow]")
                continue
            doc_search_command(
                query,
                limit=rag_limit,
                memory_uri=memory_uri,
                memory_collection=memory_collection,
                embedding_provider=embedding_provider,
                embedding_dimension=embedding_dimension,
            )
            continue
        if normalized == "/doc-index":
            selected = rest.strip()
            if not selected:
                console.print("[yellow]Usage: /doc-index <path> [--parser mineru|marker|pypdf|pdfplumber|auto] [--dry-run][/yellow]")
                continue
            parts = shlex.split(selected, posix=os.name != "nt")
            target = Path(parts[0].strip("\"'"))
            dry_run = "--dry-run" in parts
            parser = "auto"
            if "--parser" in parts:
                index = parts.index("--parser")
                if index + 1 < len(parts):
                    parser = parts[index + 1]
            doc_index_command(
                target,
                parser=parser,
                memory_uri=memory_uri,
                memory_collection=memory_collection,
                embedding_provider=embedding_provider,
                embedding_dimension=embedding_dimension,
                dedupe=rag_dedupe,
                chunk_size=DEFAULT_CHUNK_SIZE,
                chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                max_chars=DEFAULT_DOCUMENT_MAX_CHARS,
                dry_run=dry_run,
            )
            continue
        if raw.startswith("/"):
            console.print(f"[yellow]Unknown command: {command}. Type /help.[/yellow]")
            continue

        started_at = time.time()
        try:
            ask(
                raw,
                session=session,
                debug=debug,
                stream=stream,
                memory_limit=memory_limit,
                rag=rag,
                rag_limit=rag_limit,
                memory_uri=memory_uri,
                memory_collection=memory_collection,
                embedding_provider=embedding_provider,
                embedding_dimension=embedding_dimension,
                rag_kind=rag_kind,
                project_rag=project_rag,
                project_rag_limit=project_rag_limit,
                rag_auto_index=rag_auto_index,
                rag_index_kind=rag_index_kind,
                rag_dedupe=rag_dedupe,
                rag_index_tools=rag_index_tools,
                rag_index_chunk_size=DEFAULT_CHUNK_SIZE,
                rag_index_chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                auto_summary=auto_summary,
                summary_threshold=summary_threshold,
                summary_keep_recent=summary_keep_recent,
                summary_force=False,
                tool_policy=tool_policy,
                tool_write_policy=tool_write_policy,
                tool_command_policy=tool_command_policy,
                tool_destructive_policy=tool_destructive_policy,
                tool_allow=tool_allow,
                tool_deny=tool_deny,
                mcp=mcp,
                skills_dir=skills_dir,
                skills=skills,
            )
        except Exception as exc:
            console.print(Panel(f"{type(exc).__name__}: {exc}", title="Chat Turn Error", border_style="red"))
        run_id = _latest_run_id_after(started_at)
        if run_id:
            console.print(f"[dim]run_id={run_id}[/dim]")


@app.command("tui")
def tui_command(
    session: Path = typer.Option(_default_session_path(), "--session", "-s", help="JSONL session file."),
    debug: bool = typer.Option(False, "--debug", help="Print each ask turn with debug panels."),
    memory_limit: int = typer.Option(_default_memory_limit(), "--memory-limit", help="Number of recent session messages to send as short-term memory."),
    rag: bool = typer.Option(False, "--rag", help="Load third-layer RAG memory from Milvus."),
    rag_limit: int = typer.Option(_default_rag_limit(), "--rag-limit", help="Maximum number of RAG memory chunks to load."),
    memory_uri: str = typer.Option(_default_memory_uri(), "--memory-uri", help="Milvus URI or Milvus Lite db path."),
    memory_collection: str = typer.Option(_default_memory_collection(), "--memory-collection", help="Milvus collection name."),
    embedding_provider: str = typer.Option(_default_embedding_provider(), "--embedding-provider", help="Embedding provider: openai, qwen, dashscope, tongyi, or hash."),
    embedding_dimension: Optional[int] = typer.Option(_default_embedding_dimension(), "--embedding-dim", help="Embedding vector dimension."),
    rag_kind: Optional[str] = typer.Option(_default_rag_kind(), "--rag-kind", help="Only retrieve this memory kind."),
    project_rag: bool = typer.Option(_default_project_rag(), "--project-rag/--no-project-rag", help="Load project-code context from RAG memory."),
    project_rag_limit: int = typer.Option(_default_project_rag_limit(), "--project-rag-limit", help="Maximum project context chunks to load."),
    rag_auto_index: bool = typer.Option(_default_rag_auto_index(), "--rag-auto-index/--no-rag-auto-index", help="Index each TUI turn into Milvus after it finishes."),
    rag_index_kind: str = typer.Option(_default_rag_index_kind(), "--rag-index-kind", help="Memory kind for automatic RAG indexing."),
    rag_dedupe: bool = typer.Option(_default_rag_dedupe(), "--rag-dedupe/--no-rag-dedupe", help="Skip exact duplicate RAG chunks by content hash."),
    rag_index_tools: bool = typer.Option(_default_rag_index_tools(), "--rag-index-tools", help="Include tool call summaries in automatic RAG indexing."),
    auto_summary: bool = typer.Option(_default_auto_summary(), "--auto-summary/--no-auto-summary", help="Auto-compress old session history into summary memory."),
    summary_threshold: int = typer.Option(_default_summary_threshold(), "--summary-threshold", help="Compress when memory-eligible messages exceed this count."),
    summary_keep_recent: Optional[int] = typer.Option(_default_summary_keep_recent(), "--summary-keep-recent", help="Messages to keep out of summary compression."),
    tool_policy: str = typer.Option(_default_tool_policy(), "--tool-policy", help="Dangerous-tool policy: ask, auto, or deny."),
    tool_write_policy: Optional[str] = typer.Option(_default_tool_write_policy(), "--tool-write-policy", help="Override write tools: ask, auto, or deny."),
    tool_command_policy: Optional[str] = typer.Option(_default_tool_command_policy(), "--tool-command-policy", help="Override command tools: ask, auto, or deny."),
    tool_destructive_policy: Optional[str] = typer.Option(_default_tool_destructive_policy(), "--tool-destructive-policy", help="Override destructive tools: ask, auto, or deny."),
    tool_allow: Optional[str] = typer.Option(_default_tool_allow(), "--tool-allow", help="Comma-separated tools to auto-allow."),
    tool_deny: Optional[str] = typer.Option(_default_tool_deny(), "--tool-deny", help="Comma-separated tools to deny."),
    mcp: bool = typer.Option(_default_mcp_enabled(), "--mcp/--no-mcp", help="Load configured MCP server tools for TUI ask turns."),
    skills_dir: str = typer.Option(_default_skills_dir(), "--skills-dir", help="Directory containing Markdown skill files."),
    skills: Optional[str] = typer.Option(_default_skills(), "--skill", help="Comma-separated skill names or skill Markdown paths to load."),
) -> None:
    """启动 Textual 全屏终端 UI。"""
    try:
        from .tui import PiPythonLiteTui, TuiOptions
    except ImportError as exc:
        console.print("[red]textual is not installed. Run: pip install -e .[/red]")
        raise typer.Exit(1) from exc

    selected_tool_policy = _tool_policy_from_options(
        tool_policy=tool_policy,
        tool_write_policy=tool_write_policy,
        tool_command_policy=tool_command_policy,
        tool_destructive_policy=tool_destructive_policy,
        tool_allow=tool_allow,
        tool_deny=tool_deny,
    )
    PiPythonLiteTui(
        TuiOptions(
            session=session,
            debug=debug,
            memory_limit=memory_limit,
            rag=rag,
            rag_limit=rag_limit,
            memory_uri=memory_uri,
            memory_collection=memory_collection,
            embedding_provider=embedding_provider,
            embedding_dimension=embedding_dimension,
            rag_kind=rag_kind,
            project_rag=project_rag,
            project_rag_limit=project_rag_limit,
            rag_auto_index=rag_auto_index,
            rag_index_kind=rag_index_kind,
            rag_dedupe=rag_dedupe,
            rag_index_tools=rag_index_tools,
            auto_summary=auto_summary,
            summary_threshold=summary_threshold,
            summary_keep_recent=summary_keep_recent,
            tool_policy=tool_policy,
            tool_write_policy=tool_write_policy,
            tool_command_policy=tool_command_policy,
            tool_destructive_policy=tool_destructive_policy,
            tool_allow=tool_allow,
            tool_deny=tool_deny,
            mcp=mcp,
            skills_dir=skills_dir,
            skills=skills,
            project_root=_default_project_root(),
            project_include=_default_project_include(),
            project_exclude=_default_project_exclude(),
            selected_tool_policy=selected_tool_policy,
        )
    ).run()


@app.command("tools")
def tools_command() -> None:
    """列出当前注册给 LangGraph agent 的工具。"""
    for definition in TOOL_DEFINITIONS:
        network = "yes" if definition.requires_network else "no"
        confirm = "yes" if definition.danger_level in {"write", "command"} else "no"
        console.print(
            f"- {definition.name} ({definition.category}/{definition.danger_level}/network={network}/confirm={confirm}): "
            f"{definition.description}"
        )


@app.command("skills-list")
def skills_list_command(
    skills_dir: str = typer.Option(_default_skills_dir(), "--skills-dir", help="Directory containing Markdown skill files."),
    json_output: bool = typer.Option(False, "--json", help="Print JSON instead of a table."),
) -> None:
    """列出本地 Markdown skills。"""
    try:
        skills = discover_skills(skills_dir)
    except OSError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    if json_output:
        console.print(json.dumps([skill_to_dict(skill) for skill in skills], ensure_ascii=False, indent=2))
        return
    if not skills:
        console.print("(no skills found)")
        return
    table = Table("name", "description", "tags", "path")
    for skill in skills:
        table.add_row(skill.name, skill.description or "-", ",".join(skill.tags) or "-", str(skill.path))
    console.print(table)


@app.command("skills-show")
def skills_show_command(
    name: str = typer.Argument(..., help="Skill name or Markdown path."),
    skills_dir: str = typer.Option(_default_skills_dir(), "--skills-dir", help="Directory containing Markdown skill files."),
) -> None:
    """查看某个 skill 的内容。"""
    try:
        skill = load_selected_skills([name], skills_dir=skills_dir)[0]
    except OSError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    metadata = json.dumps(skill_to_dict(skill), ensure_ascii=False, indent=2)
    console.print(Panel(metadata, title="Skill Metadata", border_style="blue"))
    console.print(Panel(skill.body or "(empty)", title=f"Skill: {skill.name}", border_style="cyan"))


@app.command("skills-init")
def skills_init_command(
    name: str = typer.Argument(..., help="Skill name to create."),
    skills_dir: str = typer.Option(_default_skills_dir(), "--skills-dir", help="Directory to write the skill into."),
    description: str = typer.Option("", "--description", help="Skill description."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite an existing skill."),
) -> None:
    """创建一个本地 skill Markdown 模板。"""
    try:
        path = write_skill_template(name, skills_dir=skills_dir, description=description, overwrite=overwrite)
    except (OSError, FileExistsError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"wrote skill template to {path}")


@app.command("mcp-tools")
def mcp_tools_command(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="Config JSON file."),
) -> None:
    """发现并列出配置中的 MCP server 工具。"""
    try:
        loaded = load_config(config)
        definitions = load_mcp_tool_definitions(config=loaded, enabled=True)
    except (OSError, ValueError, MCPError) as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1) from exc

    if not definitions:
        console.print("(no MCP tools discovered)")
        return

    table = Table("tool", "category", "risk", "description")
    for definition in definitions:
        table.add_row(definition.name, definition.category, definition.danger_level, definition.description)
    console.print(table)


if __name__ == "__main__":
    app()

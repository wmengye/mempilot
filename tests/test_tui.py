"""Textual TUI helper tests."""

from pathlib import Path

from pi_python_lite.config import PiPythonLiteConfig
from pi_python_lite.tool_policy import ToolPermissionPolicy
from pi_python_lite.tui import (
    TuiOptions,
    build_ask_command,
    build_doc_index_command,
    build_doc_search_command,
    build_project_index_command,
    build_project_search_command,
    parse_doc_index_arguments,
    parse_tui_command,
    resolve_model_runtime_info,
    tui_help_text,
)


def _options() -> TuiOptions:
    return TuiOptions(
        session=Path("tmp/chat.jsonl"),
        debug=False,
        memory_limit=6,
        rag=True,
        rag_limit=4,
        memory_uri="http://localhost:19530",
        memory_collection="pi_memory",
        embedding_provider="hash",
        embedding_dimension=64,
        rag_kind="conversation",
        project_rag=True,
        project_rag_limit=3,
        rag_auto_index=True,
        rag_index_kind="debug",
        rag_dedupe=False,
        rag_index_tools=True,
        auto_summary=False,
        summary_threshold=12,
        summary_keep_recent=5,
        tool_policy="deny",
        tool_write_policy="auto",
        tool_command_policy="deny",
        tool_destructive_policy=None,
        tool_allow="write_file_tool",
        tool_deny="run_bash_tool",
        mcp=True,
        skills_dir="skills",
        skills="python-coding,rag-debug",
        project_root=".",
        project_include="README.md,src/**/*.py",
        project_exclude=".env,tmp/**",
        selected_tool_policy=ToolPermissionPolicy(default="deny", write="auto", command="deny"),
    )


def test_parse_tui_command_supports_bare_exit_and_slash_commands() -> None:
    assert parse_tui_command("exit").name == "exit"
    assert parse_tui_command("/runs").name == "runs"
    assert parse_tui_command("/project-search 权限系统").argument == "权限系统"
    assert parse_tui_command("/doc-search 合同条款").argument == "合同条款"
    assert parse_tui_command("hello") is None
    assert parse_tui_command("/missing").name == "unknown"


def test_tui_help_text_lists_project_commands() -> None:
    help_text = tui_help_text()

    assert "/project-search <query>" in help_text
    assert "/project-index [--dry-run]" in help_text
    assert "/doc-search <query>" in help_text
    assert "/doc-index <path>" in help_text


def test_build_ask_command_includes_memory_project_and_policy_options() -> None:
    command = build_ask_command("hello", _options(), executable="python")

    assert command[:5] == ["python", "-m", "pi_python_lite", "ask", "hello"]
    assert "--stream" in command
    assert "--session" in command
    assert Path(command[command.index("--session") + 1]) == Path("tmp/chat.jsonl")
    assert "--rag" in command
    assert "--project-rag" in command
    assert "--rag-auto-index" in command
    assert "--no-rag-dedupe" in command
    assert "--rag-index-tools" in command
    assert "--no-auto-summary" in command
    assert command[command.index("--embedding-dim") + 1] == "64"
    assert command[command.index("--tool-command-policy") + 1] == "deny"
    assert command[command.index("--tool-allow") + 1] == "write_file_tool"
    assert "--mcp" in command
    assert command[command.index("--skills-dir") + 1] == "skills"
    assert command[command.index("--skill") + 1] == "python-coding,rag-debug"


def test_build_project_search_command_targets_project_memory() -> None:
    command = build_project_search_command("工具权限", _options(), executable="python")

    assert command[:5] == ["python", "-m", "pi_python_lite", "project-search", "工具权限"]
    assert command[command.index("--limit") + 1] == "3"
    assert command[command.index("--memory-uri") + 1] == "http://localhost:19530"
    assert command[command.index("--embedding-provider") + 1] == "hash"


def test_build_project_index_command_supports_dry_run_and_no_dedupe() -> None:
    command = build_project_index_command(_options(), dry_run=True, executable="python")

    assert command[:4] == ["python", "-m", "pi_python_lite", "project-index"]
    assert command[command.index("--include") + 1] == "README.md,src/**/*.py"
    assert command[command.index("--exclude") + 1] == ".env,tmp/**"
    assert "--no-dedupe" in command
    assert "--dry-run" in command


def test_parse_doc_index_arguments_supports_parser_and_dry_run() -> None:
    target, parser, dry_run = parse_doc_index_arguments("docs/paper.pdf --parser mineru --dry-run")

    assert target == "docs/paper.pdf"
    assert parser == "mineru"
    assert dry_run is True


def test_build_doc_search_command_targets_document_memory() -> None:
    command = build_doc_search_command("合同条款", _options(), executable="python")

    assert command[:5] == ["python", "-m", "pi_python_lite", "doc-search", "合同条款"]
    assert command[command.index("--limit") + 1] == "4"
    assert command[command.index("--memory-uri") + 1] == "http://localhost:19530"


def test_build_doc_index_command_supports_parser_and_dry_run() -> None:
    command = build_doc_index_command("docs/paper.pdf --parser marker --dry-run", _options(), executable="python")

    assert command[:5] == ["python", "-m", "pi_python_lite", "doc-index", "docs/paper.pdf"]
    assert command[command.index("--parser") + 1] == "marker"
    assert command[command.index("--embedding-provider") + 1] == "hash"
    assert "--no-dedupe" in command
    assert "--dry-run" in command


def test_resolve_model_runtime_info_uses_default_without_secrets() -> None:
    info = resolve_model_runtime_info(config=PiPythonLiteConfig(), env={})

    assert info.api == "OpenAI"
    assert info.model == "gpt-4o-mini"
    assert info.model_source == "default"
    assert info.base_url == "OpenAI default"
    assert info.api_key_present is False
    assert info.api_key_source == "-"


def test_resolve_model_runtime_info_reports_openai_env_sources() -> None:
    info = resolve_model_runtime_info(
        config=PiPythonLiteConfig(),
        env={
            "OPENAI_MODEL": "gpt-4.1-mini",
            "OPENAI_BASE_URL": "https://api.openai.com/v1",
            "OPENAI_API_KEY": "secret-value",
        }
    )

    assert info.api == "OpenAI-compatible"
    assert info.model == "gpt-4.1-mini"
    assert info.model_source == "OPENAI_MODEL"
    assert info.base_url == "https://api.openai.com/v1"
    assert info.base_url_source == "OPENAI_BASE_URL"
    assert info.api_key_present is True
    assert info.api_key_source == "OPENAI_API_KEY"


def test_resolve_model_runtime_info_reports_deepseek_env_sources() -> None:
    info = resolve_model_runtime_info(
        config=PiPythonLiteConfig(),
        env={
            "DEEPSEEK_MODEL": "deepseek-chat",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
            "DEEPSEEK_API_KEY": "secret-value",
        }
    )

    assert info.api == "DeepSeek/OpenAI-compatible"
    assert info.model == "deepseek-chat"
    assert info.model_source == "DEEPSEEK_MODEL"
    assert info.base_url_source == "DEEPSEEK_BASE_URL"
    assert info.api_key_source == "DEEPSEEK_API_KEY"


def test_resolve_model_runtime_info_prefers_config_model_and_base_url() -> None:
    info = resolve_model_runtime_info(
        config=PiPythonLiteConfig(model="qwen-plus", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"),
        env={
            "OPENAI_MODEL": "gpt-4.1-mini",
            "OPENAI_BASE_URL": "https://api.openai.com/v1",
            "OPENAI_API_KEY": "secret-value",
        },
    )

    assert info.api == "OpenAI-compatible"
    assert info.model == "qwen-plus"
    assert info.model_source == "config.model"
    assert info.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert info.base_url_source == "config.base_url"
    assert info.api_key_source == "OPENAI_API_KEY"

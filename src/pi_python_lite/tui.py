"""Textual terminal UI for pi-python-lite."""

from __future__ import annotations

import asyncio
import os
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from rich.panel import Panel
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, Input, RichLog, Static

from .config import PiPythonLiteConfig, load_config
from .run_history import DEFAULT_RUNS_DIR, list_run_records
from .session import inspect_session_file
from .tool_policy import ToolPermissionPolicy, format_tool_policy


@dataclass(frozen=True)
class TuiOptions:
    session: Path
    debug: bool
    memory_limit: int
    rag: bool
    rag_limit: int
    memory_uri: str
    memory_collection: str
    embedding_provider: str
    embedding_dimension: Optional[int]
    rag_kind: Optional[str]
    project_rag: bool
    project_rag_limit: int
    rag_auto_index: bool
    rag_index_kind: str
    rag_dedupe: bool
    rag_index_tools: bool
    auto_summary: bool
    summary_threshold: int
    summary_keep_recent: Optional[int]
    tool_policy: str
    tool_write_policy: Optional[str]
    tool_command_policy: Optional[str]
    tool_destructive_policy: Optional[str]
    tool_allow: Optional[str]
    tool_deny: Optional[str]
    mcp: bool
    skills_dir: str
    skills: Optional[str]
    project_root: str
    project_include: str
    project_exclude: str
    selected_tool_policy: ToolPermissionPolicy


@dataclass(frozen=True)
class TuiCommand:
    name: str
    argument: str = ""


@dataclass(frozen=True)
class ModelRuntimeInfo:
    api: str
    model: str
    model_source: str
    base_url: str
    base_url_source: str
    api_key_source: str
    api_key_present: bool


def parse_tui_command(raw: str) -> TuiCommand | None:
    """Parse one TUI input line as a slash/bare command if applicable."""
    stripped = raw.strip()
    if not stripped:
        return None
    command, _, rest = stripped.partition(" ")
    normalized = command.lower()
    if normalized in {"/exit", "/quit", "exit", "quit"}:
        return TuiCommand("exit")
    if normalized in {"/help", "/session", "/runs", "/policy", "/clear"}:
        return TuiCommand(normalized.removeprefix("/"))
    if normalized in {"/project-search", "/project-index", "/doc-search", "/doc-index"}:
        return TuiCommand(normalized.removeprefix("/"), rest.strip())
    if stripped.startswith("/"):
        return TuiCommand("unknown", command)
    return None


def resolve_model_runtime_info(
    config: PiPythonLiteConfig | None = None,
    env: dict[str, str] | None = None,
) -> ModelRuntimeInfo:
    """Return safe model/API details without exposing API keys."""
    load_dotenv()
    selected_config = config or load_config()
    selected_env = env if env is not None else os.environ

    if selected_config.model:
        model = selected_config.model
        model_source = "config.model"
    elif selected_env.get("OPENAI_MODEL"):
        model = str(selected_env["OPENAI_MODEL"])
        model_source = "OPENAI_MODEL"
    elif selected_env.get("DEEPSEEK_MODEL"):
        model = str(selected_env["DEEPSEEK_MODEL"])
        model_source = "DEEPSEEK_MODEL"
    else:
        model = "gpt-4o-mini"
        model_source = "default"

    if selected_config.base_url:
        base_url = selected_config.base_url
        base_url_source = "config.base_url"
    elif selected_env.get("OPENAI_BASE_URL"):
        base_url = str(selected_env["OPENAI_BASE_URL"])
        base_url_source = "OPENAI_BASE_URL"
    elif selected_env.get("DEEPSEEK_BASE_URL"):
        base_url = str(selected_env["DEEPSEEK_BASE_URL"])
        base_url_source = "DEEPSEEK_BASE_URL"
    else:
        base_url = "OpenAI default"
        base_url_source = "default"

    if selected_env.get("OPENAI_API_KEY"):
        api_key_source = "OPENAI_API_KEY"
    elif selected_env.get("DEEPSEEK_API_KEY"):
        api_key_source = "DEEPSEEK_API_KEY"
    else:
        api_key_source = "-"

    sources = (model_source, base_url_source, api_key_source)
    if any("DEEPSEEK" in source for source in sources):
        api = "DeepSeek/OpenAI-compatible"
    elif base_url_source != "default":
        api = "OpenAI-compatible"
    else:
        api = "OpenAI"

    return ModelRuntimeInfo(
        api=api,
        model=model,
        model_source=model_source,
        base_url=base_url,
        base_url_source=base_url_source,
        api_key_source=api_key_source,
        api_key_present=api_key_source != "-",
    )


def tui_help_text() -> str:
    return "\n".join(
        [
            "Commands:",
            "/help                         show this help",
            "/exit, exit                   leave TUI",
            "/quit, quit                   leave TUI",
            "/clear                        clear chat log",
            "/session                      show active session summary",
            "/runs                         show recent run history",
            "/policy                       show active tool policy",
            "/project-search <query>       search indexed project context",
            "/project-index [--dry-run]    index project context",
            "/doc-search <query>           search indexed documents",
            "/doc-index <path>             index PDF/Markdown/text documents",
        ]
    )


def _append_value(args: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        args.extend([flag, str(value)])


def _append_enabled(args: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        args.append(flag)


def _append_dual_flag(args: list[str], true_flag: str, false_flag: str, enabled: bool) -> None:
    args.append(true_flag if enabled else false_flag)


def build_ask_command(prompt: str, options: TuiOptions, *, executable: str | None = None) -> list[str]:
    """Build a subprocess command for one `ask` turn."""
    args = [executable or sys.executable, "-m", "pi_python_lite", "ask", prompt]
    _append_enabled(args, "--stream", True)
    _append_value(args, "--session", options.session)
    _append_enabled(args, "--debug", options.debug)
    _append_value(args, "--memory-limit", options.memory_limit)
    _append_enabled(args, "--rag", options.rag)
    _append_value(args, "--rag-limit", options.rag_limit)
    _append_value(args, "--memory-uri", options.memory_uri)
    _append_value(args, "--memory-collection", options.memory_collection)
    _append_value(args, "--embedding-provider", options.embedding_provider)
    _append_value(args, "--embedding-dim", options.embedding_dimension)
    _append_value(args, "--rag-kind", options.rag_kind)
    _append_dual_flag(args, "--project-rag", "--no-project-rag", options.project_rag)
    _append_value(args, "--project-rag-limit", options.project_rag_limit)
    _append_dual_flag(args, "--rag-auto-index", "--no-rag-auto-index", options.rag_auto_index)
    _append_value(args, "--rag-index-kind", options.rag_index_kind)
    _append_dual_flag(args, "--rag-dedupe", "--no-rag-dedupe", options.rag_dedupe)
    _append_enabled(args, "--rag-index-tools", options.rag_index_tools)
    _append_dual_flag(args, "--auto-summary", "--no-auto-summary", options.auto_summary)
    _append_value(args, "--summary-threshold", options.summary_threshold)
    _append_value(args, "--summary-keep-recent", options.summary_keep_recent)
    _append_value(args, "--tool-policy", options.tool_policy)
    _append_value(args, "--tool-write-policy", options.tool_write_policy)
    _append_value(args, "--tool-command-policy", options.tool_command_policy)
    _append_value(args, "--tool-destructive-policy", options.tool_destructive_policy)
    _append_value(args, "--tool-allow", options.tool_allow)
    _append_value(args, "--tool-deny", options.tool_deny)
    _append_dual_flag(args, "--mcp", "--no-mcp", options.mcp)
    _append_value(args, "--skills-dir", options.skills_dir)
    _append_value(args, "--skill", options.skills)
    return args


def build_project_search_command(query: str, options: TuiOptions, *, executable: str | None = None) -> list[str]:
    args = [executable or sys.executable, "-m", "pi_python_lite", "project-search", query]
    _append_value(args, "--limit", options.project_rag_limit)
    _append_value(args, "--memory-uri", options.memory_uri)
    _append_value(args, "--memory-collection", options.memory_collection)
    _append_value(args, "--embedding-provider", options.embedding_provider)
    _append_value(args, "--embedding-dim", options.embedding_dimension)
    return args


def build_project_index_command(options: TuiOptions, *, dry_run: bool = False, executable: str | None = None) -> list[str]:
    args = [executable or sys.executable, "-m", "pi_python_lite", "project-index"]
    _append_value(args, "--root", options.project_root)
    _append_value(args, "--include", options.project_include)
    _append_value(args, "--exclude", options.project_exclude)
    _append_value(args, "--memory-uri", options.memory_uri)
    _append_value(args, "--memory-collection", options.memory_collection)
    _append_value(args, "--embedding-provider", options.embedding_provider)
    _append_value(args, "--embedding-dim", options.embedding_dimension)
    _append_dual_flag(args, "--dedupe", "--no-dedupe", options.rag_dedupe)
    _append_enabled(args, "--dry-run", dry_run)
    return args


def build_doc_search_command(query: str, options: TuiOptions, *, executable: str | None = None) -> list[str]:
    args = [executable or sys.executable, "-m", "pi_python_lite", "doc-search", query]
    _append_value(args, "--limit", options.rag_limit)
    _append_value(args, "--memory-uri", options.memory_uri)
    _append_value(args, "--memory-collection", options.memory_collection)
    _append_value(args, "--embedding-provider", options.embedding_provider)
    _append_value(args, "--embedding-dim", options.embedding_dimension)
    return args


def parse_doc_index_arguments(argument: str) -> tuple[str, str, bool]:
    parts = shlex.split(argument, posix=os.name != "nt")
    if not parts:
        return "", "auto", False
    target = parts[0].strip("\"'")
    dry_run = "--dry-run" in parts
    parser = "auto"
    if "--parser" in parts:
        index = parts.index("--parser")
        if index + 1 < len(parts):
            parser = parts[index + 1]
    return target, parser, dry_run


def build_doc_index_command(argument: str, options: TuiOptions, *, executable: str | None = None) -> list[str]:
    target, parser, dry_run = parse_doc_index_arguments(argument)
    args = [executable or sys.executable, "-m", "pi_python_lite", "doc-index", target]
    _append_value(args, "--parser", parser)
    _append_value(args, "--memory-uri", options.memory_uri)
    _append_value(args, "--memory-collection", options.memory_collection)
    _append_value(args, "--embedding-provider", options.embedding_provider)
    _append_value(args, "--embedding-dim", options.embedding_dimension)
    _append_dual_flag(args, "--dedupe", "--no-dedupe", options.rag_dedupe)
    _append_enabled(args, "--dry-run", dry_run)
    return args


def format_tui_runs(limit: int = 5) -> str:
    runs = list_run_records(DEFAULT_RUNS_DIR)[:limit]
    if not runs:
        return "(no run records)"
    lines = ["Recent runs:"]
    for info in runs:
        lines.append(f"{info.id}  {info.status}  {info.duration_ms}ms  tools={info.tool_call_count}  {info.prompt_preview}")
    return "\n".join(lines)


def format_tui_session(session: Path) -> str:
    info = inspect_session_file(session)
    roles = ", ".join(f"{role}:{count}" for role, count in sorted(info.role_counts.items())) or "-"
    return "\n".join(
        [
            f"path={info.path}",
            f"entries={info.entry_count}",
            f"roles={roles}",
            f"summary={'yes' if info.summary_exists else 'no'}",
        ]
    )


def latest_run_id_after(started_at: float, runs_dir: Path = DEFAULT_RUNS_DIR) -> str | None:
    for info in list_run_records(runs_dir):
        if info.timestamp >= started_at:
            return info.id
    return None


class PiPythonLiteTui(App[None]):
    """Small full-screen terminal UI around the existing CLI pipeline."""

    CSS = """
    Screen {
        background: $surface;
    }

    #main {
        height: 1fr;
    }

    #chat {
        width: 1fr;
        height: 1fr;
        border: solid $accent;
        padding: 0 1;
    }

    #side {
        width: 34;
        min-width: 28;
        border: solid $primary;
        padding: 1;
        background: $panel;
    }

    #input {
        height: 3;
    }

    #input_hint {
        height: 1;
        padding: 0 1;
        background: $panel;
        color: $text-muted;
    }
    """

    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("ctrl+l", "clear_log", "Clear"),
    ]

    def __init__(self, options: TuiOptions) -> None:
        super().__init__()
        self.options = options

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main"):
            yield RichLog(id="chat", wrap=True, markup=True, highlight=True)
            with Vertical(id="side"):
                yield Static(self._status_text(), id="status")
        yield Static("Input: type your message below and press Enter. Use /help for commands.", id="input_hint")
        yield Input(placeholder="在这里输入对话，按 Enter 发送", id="input")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "pi-python-lite"
        self.sub_title = "Textual TUI"
        log = self.query_one("#chat", RichLog)
        log.write(
            Panel.fit(
                "pi-python-lite TUI ready\nType in the bottom input box and press Enter.\nType /help for commands.",
                title="Ready",
                border_style="cyan",
            )
        )
        self.query_one("#input", Input).focus()

    def action_clear_log(self) -> None:
        self.query_one("#chat", RichLog).clear()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        value = event.value.strip()
        event.input.value = ""
        if not value:
            return

        command = parse_tui_command(value)
        if command:
            await self._handle_command(command)
            return

        self.query_one("#chat", RichLog).write(Panel(value, title="You", border_style="cyan"))
        self.run_worker(self._run_ask(value), name="ask-turn", exclusive=True)

    async def _handle_command(self, command: TuiCommand) -> None:
        log = self.query_one("#chat", RichLog)
        if command.name == "exit":
            self.exit()
            return
        if command.name == "help":
            log.write(Panel(tui_help_text(), title="Help", border_style="blue"))
            return
        if command.name == "clear":
            log.clear()
            return
        if command.name == "session":
            log.write(Panel(format_tui_session(self.options.session), title="Session", border_style="blue"))
            return
        if command.name == "runs":
            log.write(Panel(format_tui_runs(), title="Run History", border_style="blue"))
            return
        if command.name == "policy":
            log.write(Panel(format_tool_policy(self.options.selected_tool_policy), title="Tool Policy", border_style="blue"))
            return
        if command.name == "project-search":
            if not command.argument:
                log.write(Text("Usage: /project-search <query>", style="yellow"))
                return
            self.run_worker(
                self._run_subprocess(build_project_search_command(command.argument, self.options), title="Project Search"),
                name="project-search",
                exclusive=True,
            )
            return
        if command.name == "project-index":
            dry_run = "--dry-run" in command.argument.split()
            self.run_worker(
                self._run_subprocess(build_project_index_command(self.options, dry_run=dry_run), title="Project Index"),
                name="project-index",
                exclusive=True,
            )
            return
        if command.name == "doc-search":
            if not command.argument:
                log.write(Text("Usage: /doc-search <query>", style="yellow"))
                return
            self.run_worker(
                self._run_subprocess(build_doc_search_command(command.argument, self.options), title="Document Search"),
                name="doc-search",
                exclusive=True,
            )
            return
        if command.name == "doc-index":
            target, _parser, _dry_run = parse_doc_index_arguments(command.argument)
            if not target:
                log.write(Text("Usage: /doc-index <path> [--parser mineru|marker|pypdf|pdfplumber|auto] [--dry-run]", style="yellow"))
                return
            self.run_worker(
                self._run_subprocess(build_doc_index_command(command.argument, self.options), title="Document Index"),
                name="doc-index",
                exclusive=True,
            )
            return
        log.write(Text(f"Unknown command: {command.argument}. Type /help.", style="yellow"))

    async def _run_ask(self, prompt: str) -> None:
        started_at = time.time()
        await self._run_subprocess(build_ask_command(prompt, self.options), title="Assistant")
        run_id = latest_run_id_after(started_at)
        if run_id:
            self.query_one("#chat", RichLog).write(Text(f"run_id={run_id}", style="dim"))
            self._refresh_status(run_id)

    async def _run_subprocess(self, command: list[str], *, title: str) -> None:
        log = self.query_one("#chat", RichLog)
        input_widget = self.query_one("#input", Input)
        input_widget.disabled = True
        log.write(Text("running...", style="dim"))
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout_parts: list[str] = []
            stderr_parts: list[str] = []
            display_buffer = ""
            log.write(Text(f"{title}:", style="bold green"))

            async def read_stdout() -> None:
                nonlocal display_buffer
                if process.stdout is None:
                    return
                while True:
                    data = await process.stdout.read(128)
                    if not data:
                        break
                    text = data.decode("utf-8", errors="replace")
                    stdout_parts.append(text)
                    display_buffer += text
                    while "\n" in display_buffer or len(display_buffer) >= 40:
                        if "\n" in display_buffer:
                            line, display_buffer = display_buffer.split("\n", 1)
                            log.write(Text(line))
                        else:
                            log.write(Text(display_buffer))
                            display_buffer = ""
                if display_buffer:
                    log.write(Text(display_buffer))
                    display_buffer = ""

            async def read_stderr() -> None:
                if process.stderr is None:
                    return
                while True:
                    data = await process.stderr.read(1024)
                    if not data:
                        break
                    stderr_parts.append(data.decode("utf-8", errors="replace"))

            await asyncio.gather(read_stdout(), read_stderr())
            await process.wait()
        except Exception as exc:
            log.write(Panel(f"{type(exc).__name__}: {exc}", title="Execution Error", border_style="red"))
        else:
            output = "".join(stdout_parts).strip()
            error = "".join(stderr_parts).strip()
            if error:
                log.write(Panel(error, title="stderr", border_style="red"))
            if not output and not error:
                log.write(Text(f"{title} finished with no output.", style="dim"))
        finally:
            input_widget.disabled = False
            input_widget.focus()

    def _status_text(self, latest_run_id: str | None = None) -> str:
        policy = self.options.selected_tool_policy
        model = resolve_model_runtime_info()
        lines = [
            "Status",
            "",
            "Model",
            f"api: {model.api}",
            f"model: {model.model}",
            f"model_source: {model.model_source}",
            f"base_url: {model.base_url}",
            f"base_url_source: {model.base_url_source}",
            f"api_key: {'present' if model.api_key_present else 'missing'}",
            f"api_key_source: {model.api_key_source}",
            "",
            "Memory",
            "stream: True",
            f"session: {self.options.session}",
            f"rag: {self.options.rag}",
            f"project_rag: {self.options.project_rag}",
            f"mcp: {self.options.mcp}",
            f"skills: {self.options.skills or '-'}",
            f"memory_uri: {self.options.memory_uri}",
            f"embedding: {self.options.embedding_provider}",
            f"embedding_dim: {self.options.embedding_dimension or '-'}",
            "",
            "Policy",
            f"policy: {policy.default}",
            f"write: {policy.write or '-'}",
            f"command: {policy.command or '-'}",
            "",
            "Keys",
            "ctrl+q quit",
            "ctrl+l clear",
        ]
        if latest_run_id:
            lines.extend(["", f"latest_run: {latest_run_id}"])
        return "\n".join(lines)

    def _refresh_status(self, latest_run_id: str | None = None) -> None:
        self.query_one("#status", Static).update(self._status_text(latest_run_id))
